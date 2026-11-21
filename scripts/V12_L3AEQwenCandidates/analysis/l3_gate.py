"""[V12 후보 ①] L3AE 점수가 V10 특징(FREEDOM 포함) 위에 더 보태는가 — fold 3개 XGBoost 확인 실험 — 담당: kwonyeonghun (권영훈)

검증된 판정 도구 (FREEDOM +1.05% → 리더보드 +1.15%, GFF −0.13% → 효과 없음을 맞힘). 판정 기준: +0.6% 이상.
  기준(v10)  = V10과 같은 특징 100개 (기본 98 + fr_s, fr_rank). 모델은 V11_gate/v10에 이미 있음 (Recall@20 0.07904).
  비교(v10l) = + l3_s, l3_rank (l3ae.py, λ=500, λF=0.3, γ=300 — sideease_check.py에서 fold 42 A 유저로 고름)
단일 비교(sideease_check.py)에서는 통과 기준 중 '후보 밖 새 정답 ≥ 534'를 못 넘음(254개). 그 기준은 후보 확대 가치를 본 것이고
  L3AE의 강점(상위 정확도 Recall@20 0.05365, EASE +17.8%, FREEDOM +15.4%)은 특징 가치라서, 특징 가치를 재는 이 실험으로 판정한다.
학습 = fold 42·1·2의 A 유저 표본(V10 특징 사본 …sub20f.pkl에 새 열 → …sub20fl.pkl), 조기 종료 = fold 42 B 표본, 평가 = fold 42 B 전체 후보.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from l3ae import L3AE, semantic_matrix  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = [42, 1, 2]
SEEDS = (42, 43)
D = OUTPUT_DIR / "V12_gate"
NEW = ["l3_s", "l3_rank"]


def main():
    t0 = time.time()
    D.mkdir(exist_ok=True)
    train = load_train()
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    side = D / "o42_B_l3.npy"
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    S = semantic_matrix()

    paths = {}
    for o in FOLDS:
        t = time.time()
        a_half, b_half = R.halves(o, None, A)
        need = [MF.sub_file(a_half)] + ([MF.sub_file(b_half)] if o == SEED else [])
        src = [q.with_name(q.stem + "f.pkl") for q in need]
        out = [q.with_name(q.stem + "fl.pkl") for q in need]
        paths[o] = out
        if all(q.exists() for q in out) and (o != SEED or side.exists()):
            continue
        m = L3AE(split_per_user(train, seed=o)[0], S=S)
        for s_, d_ in zip(src, out):
            if not d_.exists():
                F = pd.read_pickle(s_)
                F["l3_s"], F["l3_rank"] = m.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())
                pd.to_pickle(F, d_)
                del F
        if o == SEED and not side.exists():
            np.save(side, np.stack(m.features(u, i)))
        del m
        log(f"fold {o}: L3AE + 특징 ({time.time() - t:.0f}s)")
    del S

    tr_paths, dva = [paths[o][0] for o in FOLDS], paths[SEED][1]
    allf = R.feats_of(pd.read_pickle(tr_paths[0]).iloc[:5], "raw")
    base = [c for c in allf if c not in NEW]
    assert "fr_s" in base and "fr_rank" in base and len(base) == 100, len(base)
    variants = {"v10": (OUTPUT_DIR / "V11_gate" / "v10", base), "v10l": (D / "v10l", base + NEW)}
    for name, (mdir, feats) in variants.items():
        mdir.mkdir(exist_ok=True)
        MF.train_xgb(mdir, tr_paths, feats, SEEDS, dva)  # v10은 이미 있으면 건너뜀

    import xgboost as xgb

    OB = R.load(R.halves(SEED, None, A)[1])
    assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
    OB["fr_s"], OB["fr_rank"] = np.load(OUTPUT_DIR / "V10_freedom" / "o42_B.npy")
    OB["l3_s"], OB["l3_rank"] = np.load(side)

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float)

    H = {}
    for name, (mdir, feats) in variants.items():
        p = np.zeros(len(OB))
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(mdir / f"xgb_s{s}.json")
            nt = int((mdir / f"xgb_s{s}.trees").read_text())
            for a in range(0, len(OB), 2_000_000):
                d = xgb.DMatrix(OB.iloc[a:a + 2_000_000][feats].to_numpy(np.float32), feature_names=list(feats))
                p[a:a + 2_000_000] += m.predict(d, iteration_range=(0, nt))
        H[name] = hits(p)
        log(f"  {name}: Recall@20 {H[name].sum() / den.sum():.5f}")
        if name == "v10l":
            imp = m.get_score(importance_type="gain")
            tot = sum(imp.values())
            log("  v10l 중요도 상위: " + ", ".join(f"{k} {v / tot:.3f}" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:10]))
    np.save(D / "hits_B.npy", np.stack([usB, H["v10"], H["v10l"], den]))
    R.paired("L3AE 특징 추가 − V10 특징 (XGBoost, fold 3개)", H["v10l"], H["v10"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
