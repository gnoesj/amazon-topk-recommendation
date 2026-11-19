"""V5 설계 근거 — 서브샘플 수 k에 따라 최종 추천(top-20)이 얼마나 바뀌는가 — 저장된 V4 예측(Q, P_s 8개)만 사용.
겹치지 않는 서브샘플 묶음끼리 비교해서, k를 늘릴 때 남은 변화량을 추정한다."""
import sys

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_REPO = _P(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO))
from src.config import OUTPUT_DIR  # noqa: E402
out = str(OUTPUT_DIR)  # V4 run_all.py가 만든 Q·서브샘플 예측 캐시를 읽음
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
K = 20
subs = [42, 1, 2, 3, 4, 5, 6, 7]
Q = pd.read_pickle(f"{out}/kwonyeonghun_V4_Q_raw.pkl")["pred"].rename("Q")
P = {s: pd.read_pickle(f"{out}/kwonyeonghun_V4_P{s}_raw.pkl")["pred"].rename(f"P{s}") for s in subs}
D = pd.concat([Q] + list(P.values()), axis=1).fillna(0).astype(np.float32)
key = D.index.to_numpy()
u = key // 100000
o_u = np.argsort(u, kind="stable")
u_sorted = u[o_u]
print(f"후보 {len(D):,}행 (Q·P 합집합)")


def top20(pred):
    o = o_u[np.lexsort((-pred[o_u], u_sorted))]
    uo = u[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
    sel = o[(np.arange(len(uo)) - start) < K]
    return pd.Series(key[sel] % 100000, index=u[sel]).groupby(level=0).apply(frozenset)


def mix(group, w=0.5):
    p = D[[f"P{s}" for s in group]].to_numpy().mean(1)
    return (1 - w) * D["Q"].to_numpy() + w * p


def diff(a, b):
    return 20 - a.combine(b, lambda x, y: len(x & y)).mean()


T = {}
T["k8"] = top20(mix(subs))
T["k3 (V3)"] = top20(mix([42, 1, 2]))
print(f"검증: k3 vs k8 바뀐 개수 {diff(T['k3 (V3)'], T['k8']):.2f}/20  (리더보드 0.08060 → 0.08118, +0.72%)")
rng = np.random.default_rng(0)
print("\n== 겹치지 않는 서브샘플 묶음끼리 비교 (최종 혼합 w=0.5 기준, 유저당 바뀐 top-20 개수)")
for k in (1, 2, 4):
    ds = []
    for _ in range(4 if k < 4 else 1):
        perm = rng.permutation(subs) if k < 4 else np.array(subs)
        a, b = perm[:k].tolist(), perm[k:2 * k].tolist()
        ds.append(diff(top20(mix(a)), top20(mix(b))))
    print(f"  서브샘플 {k}개 묶음 vs 다른 {k}개 묶음: {np.mean(ds):.2f}")
print("\n== 비율 w에 따른 변화 (k=8)")
for w in (0.3, 0.4, 0.6):
    print(f"  w={w} vs w=0.5: {diff(top20(mix(subs, w)), T['k8']):.2f}  (w=0.7은 리더보드 −0.00004)")
