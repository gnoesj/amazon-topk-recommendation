"""[V11 2단계] 리뷰 그래프 FREEDOM 점수가 V10 특징(기존 FREEDOM 포함) 위에 더 보태는가 — fold 3개 XGBoost 확인 실험 — 담당: kwonyeonghun (권영훈)

검증된 판정 도구 (FREEDOM +1.05% → 리더보드 상승, GFF −0.13% → 효과 없음을 맞힘).
  기준(v10) = V10과 같은 특징 100개 (기본 98 + fr_s, fr_rank)
  비교(v10r) = + frr_s, frr_rank : 상품 그래프 = 2/3·(설명 텍스트·속성) + 1/3·(리뷰 텍스트, fold마다 보이는 리뷰만), 90 에폭
    (analysis/rev_check.py: 단일 Recall@20 +1.6%, @50 +3.3%, 후보 밖 새 정답 +17%; 에폭 90은 그 실험에서 A 유저로 고른 값)
학습 = fold 42·1·2의 A 유저 표본(V10 특징 사본 …sub20f.pkl에 새 열 추가 → …sub20fr.pkl), 조기 종료 = fold 42 B 표본, 평가 = fold 42 B 전체 후보.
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
import gpu  # noqa: E402
from freedom import FreedomModel, item_graph  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402
from review_graph import review_embeddings, review_graph  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = [42, 1, 2]
SEEDS = (42, 43)
D = OUTPUT_DIR / "V11_gate"
NEW = ["frr_s", "frr_rank"]
C_REV, EPOCHS = 1 / 3, 90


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
    E_st, rev = gpu.load_st_embeddings(), review_embeddings()
    G_meta = item_graph(load_meta_arrays(), E_st)
    side = D / "o42_B_frr.npy"

    paths = {}
    for o in FOLDS:
        t = time.time()
        a_half, b_half = R.halves(o, None, A)
        need = [MF.sub_file(a_half)] + ([MF.sub_file(b_half)] if o == SEED else [])
        src = [q.with_name(q.stem + "f.pkl") for q in need]            # V10 FREEDOM 특징 사본
        out = [q.with_name(q.stem + "fr.pkl") for q in need]
        paths[o] = out
        if all(q.exists() for q in out) and (o != SEED or side.exists()):
            continue
        vis = split_per_user(train, seed=o)[0]
        G = ((1 - C_REV) * G_meta + C_REV * review_graph(vis, rev)).coalesce()
        fm = FreedomModel(vis, E_st, G)
        fm.train_epochs(EPOCHS)
        for s_, d_ in zip(src, out):
            if not d_.exists():
                F = pd.read_pickle(s_)
                F["frr_s"], F["frr_rank"] = fm.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())
                pd.to_pickle(F, d_)
                del F
        if o == SEED and not side.exists():
            F = pd.read_pickle(b_half)
            np.save(side, np.stack(fm.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())))
            del F
        del fm, G
        log(f"fold {o}: 리뷰 그래프 FREEDOM {EPOCHS} 에폭 + 특징 ({time.time() - t:.0f}s)")

    tr_paths, dva = [paths[o][0] for o in FOLDS], paths[SEED][1]
    allf = R.feats_of(pd.read_pickle(tr_paths[0]).iloc[:5], "raw")
    base = [c for c in allf if c not in NEW]
    assert "fr_s" in base and "fr_rank" in base and len(base) == 100, len(base)
    variants = {"v10": base, "v10r": base + NEW}
    for name, feats in variants.items():
        (D / name).mkdir(exist_ok=True)
        MF.train_xgb(D / name, tr_paths, feats, SEEDS, dva)

    import xgboost as xgb

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    OB = R.load(R.halves(SEED, None, A)[1])
    assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
    OB["fr_s"], OB["fr_rank"] = np.load(OUTPUT_DIR / "V10_freedom" / "o42_B.npy")
    OB["frr_s"], OB["frr_rank"] = np.load(side)

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float)

    H = {}
    for name, feats in variants.items():
        p = np.zeros(len(OB))
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(D / name / f"xgb_s{s}.json")
            nt = int((D / name / f"xgb_s{s}.trees").read_text())
            for a in range(0, len(OB), 2_000_000):
                d = xgb.DMatrix(OB.iloc[a:a + 2_000_000][feats].to_numpy(np.float32), feature_names=list(feats))
                p[a:a + 2_000_000] += m.predict(d, iteration_range=(0, nt))
        H[name] = hits(p)
        log(f"  {name}: Recall@20 {H[name].sum() / den.sum():.5f}")
        if name == "v10r":
            imp = m.get_score(importance_type="gain")
            tot = sum(imp.values())
            log("  v10r 중요도 상위: " + ", ".join(f"{k} {v / tot:.3f}" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:10]))
    R.paired("리뷰 그래프 FREEDOM 추가 − V10 특징 (XGBoost, fold 3개)", H["v10r"], H["v10"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
