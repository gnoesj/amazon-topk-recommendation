"""[V9 사전 확인] 학습 fold 수가 포화됐는가: XGBoost를 fold 8개로 학습해 V8 로컬(16개)과 같은 B 유저에서 비교.
8 → 16개에서 여전히 오르면 16 → 32개도 오를 여지가 있다 (V8 학습 곡선: 1 → 2 → 3개 0.07537 → 0.07605 → 0.07724, 16개 0.08020).
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS8 = [42, 1, 2, 3, 4, 5, 6, 7]
SEEDS = (42, 43)


def main():
    t0 = time.time()
    D = OUTPUT_DIR / "V9_sat8"
    D.mkdir(exist_ok=True)
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], np.float64)
    paths = [MF.sub_file(R.halves(o, None, A)[0]) for o in FOLDS8]
    hb = R.halves(SEED, None, A)[1]
    dva = MF.sub_file(hb)
    import pandas as pd

    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    MF.train_xgb(D, paths, feats, SEEDS, dva)
    import xgboost as xgb

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    OB = R.load(hb)
    assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
    p = np.zeros(len(OB))
    for s in SEEDS:
        m = xgb.Booster()
        m.load_model(D / f"xgb_s{s}.json")
        nt = int((D / f"xgb_s{s}.trees").read_text())
        for a in range(0, len(OB), 2_000_000):
            d = xgb.DMatrix(OB.iloc[a:a + 2_000_000][feats].to_numpy(np.float32), feature_names=list(feats))
            p[a:a + 2_000_000] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE)
    del OB
    p16 = np.load(OUTPUT_DIR / "V8_local" / "pred8.npz")["xgb"]

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)

    h8, h16 = hits(p), hits(p16)
    log(f"XGBoost (시드 2개 평균) fold 8개 {h8.sum() / den.sum():.5f} → 16개 {h16.sum() / den.sum():.5f}")
    R.paired("fold 16개 − 8개", h16, h8, den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
