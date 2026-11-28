"""실험 3 (최상윤) — 후보 출처 feature(A) / 모델 순위 요약·일치도 feature(B) / 둘 다(C).

근거 (분석 1-2): 텍스트·BPR·VAE만 찾은 정답은 랭커가 3~9%만 top-20에 올리지만, 순서 출처만 찾은 정답은 67%가 올라간다.
현재 랭커는 후보가 어느 모델에서 왔는지(src)를 feature로 받지 않는다 (ranker.DROP에 src 포함).

    python .../source_features.py            # A, B, C 모두
    python .../source_features.py A          # 하나만

설정: V4와 같은 XGBoost(lr 0.03, 1,800 rounds 고정), A 유저(fold 42·1·2)로 학습, 시드 42·43·44 평균 예측.
평가: B1 유저(개발용). 기준점 = 같은 설정의 기존 feature 랭커 (outputs/sean237333_V6_xgb_raw_A) → 0.07830.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "공통모듈"))  # 두 시스템 공통 모듈
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ops as gpu  # noqa: E402
import ranker as R  # noqa: E402
from features import BIT, SOURCES  # noqa: E402
from base_features import log  # noqa: E402
from local_eval import ROUNDS, hits, setup, split_b, train_parts_frame, user_rank, xgb_models  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402

MODEL_GROUPS = {}
for _name, *_ in SOURCES:
    MODEL_GROUPS.setdefault(_name.rsplit("_", 1)[0], []).append(_name)
# 유저 안 순위(r_*)가 있는 후보 생성 모델 점수 (순서 출처는 r_ 없음)
RANK_MODELS = ["r_rp3", "r_ease", "r_bpr", "r_lsa", "r_st", "r_gfcf", "r_ials", "r_uknn", "r_sd", "r_vae"]


def add_src(F):
    """A: 출처 비트(17개)와 모델 단위 출처 개수."""
    src = F["src"].to_numpy()
    for name, *_ in SOURCES:
        F[f"src_{name}"] = ((src & BIT[name]) != 0).astype(np.int8)
    n = np.zeros(len(F), np.int8)
    for names in MODEL_GROUPS.values():
        b = 0
        for nm in names:
            b |= BIT[nm]
        n += ((src & b) != 0).astype(np.int8)
    F["src_n_models"] = n
    cf = ("rp3", "ease", "bpr", "gfcf", "ials", "uknn", "vae")
    txt = ("lsa", "st")
    F["src_cf_n"] = sum(F[f"src_{nm}"] for g in cf for nm in MODEL_GROUPS[g]).clip(upper=len(cf)).astype(np.int8)
    F["src_text_any"] = (sum(F[f"src_{nm}"] for g in txt for nm in MODEL_GROUPS[g]) > 0).astype(np.int8)
    return F


def add_rank_summary(F):
    """B: 모델별 유저 안 순위 요약. 모든 후보가 모든 모델 점수를 가지므로 순위 결측은 없다."""
    Rm = np.log1p(F[RANK_MODELS].to_numpy(np.float32))
    srt = np.sort(Rm, axis=1)
    F["rk_best"] = srt[:, 0]
    F["rk_second"] = srt[:, 1]
    F["rk_median"] = np.median(Rm, axis=1).astype(np.float32)
    F["rk_std"] = Rm.std(axis=1).astype(np.float32)
    raw = F[RANK_MODELS].to_numpy()
    F["rk_top20_votes"] = (raw <= 20).sum(axis=1).astype(np.int8)
    F["rk_top50_votes"] = (raw <= 50).sum(axis=1).astype(np.int8)
    F["rk_rrf"] = (1.0 / (60.0 + raw)).sum(axis=1).astype(np.float32)
    return F


GROUPS = {"A": (add_src,), "B": (add_rank_summary,), "C": (add_src, add_rank_summary)}


def apply(F, group):
    for fn in GROUPS[group]:
        F = fn(F)
    return F


def paired(name, h, h0, den):
    """같은 유저끼리 bootstrap (유저 단위 재표집 후 전체 hit 합 / 전체 정답 합)."""
    d = h - h0
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    boots = d[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    diff = d.sum() / den.sum()
    p = (boots <= 0).mean()
    log(f"  >> {name}: {diff:+.5f} ({d.sum() / h0.sum() * 100:+.2f}%)  95% CI [{lo:+.5f}, {hi:+.5f}]  P(차이≤0)={p:.3f}")
    return diff, lo, hi, p


def new_source_share(u, pred, src):
    """top-20 중 '기존 출처(rp3·ease top150, 순서 top30)에 없는 후보' 비율 (팀원 진단과 같은 정의)."""
    old = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]
    r = user_rank(u, pred)
    top = r <= K
    return float(((src[top] & old) == 0).mean())


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    groups = sys.argv[1:] or ["A", "B", "C"]
    t0 = time.time()
    A, gt, usB, den, parts, evalB = setup()
    B1, _ = split_b(usB)
    FB = R.load(evalB)
    FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
    gt1 = {u: gt[u] for u in B1}
    den1 = np.array([min(len(gt1[u]), K) for u in B1], np.float64)
    uB, iB, srcB = FB["user_id"].to_numpy(), FB["item_id"].to_numpy(), FB["src"].to_numpy()
    base_feats = R.feats_of(FB.iloc[:5], "raw")

    F = train_parts_frame(parts, eval_users=usB)
    base_models = xgb_models(F, base_feats, "xgb_raw_A")
    p0 = np.mean([R.predict(m, FB, base_feats, ROUNDS) for m in base_models], axis=0)
    h0 = hits(uB, iB, p0, gt1, B1)
    log(f"준비 {time.time() - t0:.0f}s | 기준점 B1 Recall@20 {h0.sum() / den1.sum():.5f}  (기록 0.07830)  "
        f"| top-20 새 출처 {new_source_share(uB, p0, srcB) * 100:.1f}%")

    rows = []
    for g in groups:
        t = time.time()
        Fg = apply(F.copy(), g)
        FBg = apply(FB.copy(), g)
        feats = R.feats_of(FBg.iloc[:5], "raw")
        new = [c for c in feats if c not in base_feats]
        models = xgb_models(Fg, feats, f"exp3_{g}")
        del Fg
        preds = [R.predict(m, FBg, feats, ROUNDS) for m in models]
        hs = [hits(uB, iB, p, gt1, B1) for p in preds]
        p = np.mean(preds, axis=0)
        h = hits(uB, iB, p, gt1, B1)
        log(f"[{g}] feature +{len(new)}개 | 시드별 " + " / ".join(f"{x.sum() / den1.sum():.5f}" for x in hs)
            + f" | 평균 예측 {h.sum() / den1.sum():.5f} | top-20 새 출처 {new_source_share(uB, p, srcB) * 100:.1f}% | {time.time() - t:.0f}s")
        imp = pd.Series(models[0].get_score(importance_type="total_gain")).reindex(feats).fillna(0)
        imp = imp / imp.sum()
        top_new = imp[new].sort_values(ascending=False).head(6)
        log(f"    새 feature 중요도 합 {imp[new].sum():.3f} | 상위: " + ", ".join(f"{k} {v:.3f}" for k, v in top_new.items()))
        diff, lo, hi, pv = paired(f"{g} − 기준점", h, h0, den1)
        rows.append({"group": g, "n_new": len(new), "recall_B1": h.sum() / den1.sum(), "diff": diff, "ci_lo": lo,
                     "ci_hi": hi, "p_le0": pv, "minutes": (time.time() - t) / 60})
        np.save(OUTPUT_DIR / f"sean237333_hitsB1_exp3_{g}.npy", np.stack([B1, h, den1]))
        del FBg, preds
    np.save(OUTPUT_DIR / "sean237333_hitsB1_baseline.npy", np.stack([B1, h0, den1]))
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "sean237333_exp3_results.csv", index=False)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
