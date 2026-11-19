"""V4 설계 근거 — V3 서브샘플 예측 진단: 서브샘플마다 top-20이 얼마나 다른가 (= 서브샘플을 늘리면 줄일 수 있는 노이즈).
저장된 V3 랭커(fold s 제외, V3 run_all.py가 만듦)로 fold 42·1의 test 조건 예측 P_42, P_1을 다시 만들어 비교."""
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
import xgboost as xgb  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users  # noqa: E402

R.KIND = "xgb"
test_users = load_test_users()
A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)


def top20(df):
    o = np.lexsort((-df["pred"].to_numpy(), df["user_id"].to_numpy()))
    u, i = df["user_id"].to_numpy()[o], df["item_id"].to_numpy()[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    return {int(u[a]): set(i[a:a + K][u[a:a + K] == u[a]].tolist()) for a in first}


def ov(a, b):
    us = sorted(set(a) & set(b))
    return np.mean([len(a[u] & b[u]) for u in us])


P, cand = {}, {}
for o in (42, 1):
    t = time.time()
    m = xgb.Booster()
    m.load_model(OUTPUT_DIR / f"V3_raw_r1800_without{o}" / "seed42.json")
    parts = []
    for half in R.halves(o, None, A):
        F = R.load(half)
        F = F[F["y"] == 0]
        feats = R.feats_of(F.iloc[:5], "raw")
        parts.append(pd.DataFrame({"user_id": F["user_id"].to_numpy(), "item_id": F["item_id"].to_numpy(),
                                   "pred": R.predict(m, F, feats, 1800)}))
        del F
    df = pd.concat(parts, ignore_index=True)
    cand[o] = set((df["user_id"].to_numpy().astype(np.int64) * 100000 + df["item_id"].to_numpy()).tolist())
    P[o] = top20(df)
    print(f"P_{o} 예측 완료 ({time.time() - t:.0f}s)")

Q = pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V3_qmap_raw_f3_pred.pkl")
MIX = pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V3_mix_raw_f3_pred.pkl")
M = MIX.merge(Q, on=["user_id", "item_id"], how="left", suffixes=("_m", "_q"))
P3 = pd.DataFrame({"user_id": M["user_id"], "item_id": M["item_id"], "pred": 2 * M["pred_m"] - M["pred_q"].fillna(0)})
tq, tm, tp3 = top20(Q), top20(MIX), top20(P3)
print("\n== 유저당 top-20 겹치는 개수 (20개 중)")
print(f"  P_42 vs P_1 (서브샘플끼리)     {ov(P[42], P[1]):.2f}")
print(f"  P_42 vs P3 (3개 평균)          {ov(P[42], tp3):.2f}")
print(f"  Q vs P3                        {ov(tq, tp3):.2f}")
print(f"  Q vs mix (0.08025 vs 0.08060)  {ov(tq, tm):.2f}")
print(f"  P3 vs mix                      {ov(tp3, tm):.2f}")
both = sum(1 for u, s in P[42].items() for i in s if u * 100000 + i in cand[1])
tot = sum(len(s) for s in P[42].values())
print(f"\nP_42 top-20 중 fold 1 서브샘플 후보에도 있는 비율: {both / tot * 100:.1f}%  (없으면 평균에서 0점 처리됨)")
