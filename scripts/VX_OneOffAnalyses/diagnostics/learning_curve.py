"""학습 fold 수에 따른 랭커 점수 (XGBoost, V3 설정, 시드 42). 평가는 V3~V7과 같은 fold 42 B 유저."""
import sys, time
import numpy as np, pandas as pd
V = "C:/Users/dksdi/dm_work/gnoesj/scripts/V6"
for p in ("C:/Users/dksdi/dm_work/gnoesj", "C:/Users/dksdi/dm_work/gnoesj/scripts", V + "/gnoesj_base", V):
    sys.path.insert(0, p)
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import ranker as R
from src.config import K, SEED
from src.data import load_train
from src.metrics import gt_from_df
from src.split import split_per_user
R.KIND = "xgb"; R.XGB_PARAMS["eta"] = 0.03
_, va = split_per_user(load_train(), seed=SEED)
gt = gt_from_df(va); users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
den = np.array([min(len(gt[u]), K) for u in usB], np.float64)
hb = R.halves(SEED, None, A)[1]
OB = R.load(hb); dva_df = pd.read_pickle(hb.with_name(hb.stem + "pos.pkl"))
paths = {o: R.halves(o, None, A)[0].with_name(R.halves(o, None, A)[0].stem + "pos.pkl") for o in (42, 1, 2)}
feats = R.feats_of(dva_df.iloc[:5], "raw")
for folds in ((42,), (42, 1), (42, 1, 2)):
    t = time.time()
    F = pd.concat([pd.read_pickle(paths[o]) for o in folds], ignore_index=True)
    n, npos = len(F), int(F["y"].sum())
    dtr = R.dmat(F, feats); del F
    dva = R.dmat(dva_df, feats, ref=dtr)
    m, nt = R.fit(dtr, 42, dva)
    rec = R.top_k(OB["user_id"].to_numpy(), OB["item_id"].to_numpy(), R.predict(m, OB, feats, nt))
    h = np.array([len(set(rec.get(int(u), [])) & gt[u]) for u in usB], np.float64)
    print(f"fold {len(folds)}개 {folds}: 학습 {n:,}행 (정답 {npos:,}개) → Recall@20 {h.sum() / den.sum():.5f}  (트리 {nt}, {time.time() - t:.0f}s)")
    del dtr, dva
