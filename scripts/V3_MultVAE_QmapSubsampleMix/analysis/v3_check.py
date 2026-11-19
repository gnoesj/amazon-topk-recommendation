"""V3 로컬 점수: A 유저(fold 42·1·2)로 학습, fold 42 B 유저로 평가. V2(같은 방식, 시드 42·43 평균)와 paired 비교."""
import sys
import time

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import ranker as R  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

R.KIND = "xgb"
R.XGB_PARAMS["eta"] = 0.03
_, va = split_per_user(load_train(), seed=SEED)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
den = np.array([min(len(gt[u]), K) for u in usB], np.float64)
t = time.time()
trainA = pd.concat([R.load_train_part(R.halves(o, None, A)[0]) for o in (42, 1, 2)], ignore_index=True)
feats = R.feats_of(trainA, "raw")
dtr = R.dmat(trainA, feats)
n = len(trainA)
del trainA
OB = R.load(R.halves(SEED, None, A)[1])
dva = R.dmat(R.with_pos(OB), feats, ref=dtr)
print(f"준비 {time.time() - t:.0f}s | 학습 {n:,}행, feature {len(feats)}개 | B 후보 상한 {OB['y'].sum() / den.sum():.4f}")
hs = []
for seed in (42, 43):
    t = time.time()
    m, nt = R.fit(dtr, seed, dva)
    rec = R.top_k(OB["user_id"].to_numpy(), OB["item_id"].to_numpy(), R.predict(m, OB, feats, nt))
    hs.append(np.array([len(set(rec.get(int(u), [])) & gt[u]) for u in usB], np.float64))
    print(f"  V3 seed {seed}: Recall@20 {hs[-1].sum() / den.sum():.5f}  trees {nt}  ({time.time() - t:.0f}s)")
    if seed == 42:
        imp = pd.Series(m.get_score(importance_type="total_gain")).reindex(feats).fillna(0)
        imp = imp / imp.sum()
        print("  VAE feature 중요도: " + ", ".join(f"{c} {imp[c]:.4f}" for c in ("s_vae", "r_vae", "z_vae")))
h = np.mean(hs, axis=0)
print(f"== V3 Recall@20 = {h.sum() / den.sum():.5f}")
np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_V3_raw.npy", np.stack([usB, h, den]))
ref = OUTPUT_DIR / "kwonyeonghun_hitsB_V2_raw.npy"  # V2의 analysis/v2_check2.py가 만듦
if ref.exists():
    u0, h0, _ = np.load(ref)
    assert np.array_equal(u0, usB)
    print(f"  V2 (같은 방식) = {h0.sum() / den.sum():.5f}")
    R.paired("V3 − V2", h, h0, den)
else:
    print("  V2 결과 파일이 없어 비교를 건너뜀 (V2의 analysis/v2_check2.py를 먼저 실행)")
