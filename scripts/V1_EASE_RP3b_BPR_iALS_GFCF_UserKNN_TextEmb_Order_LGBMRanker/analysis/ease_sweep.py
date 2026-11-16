"""EASE 설정 탐색 + 견고성 확인. usage: python -I ease_sweep.py <repo>"""
import sys, time
import numpy as np
from scipy.linalg import lapack
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.data import load_train, to_csr
from src.metrics import gt_from_df, recall_at_k
from src.split import split_per_user
from src.topk import topk_batched

def fit(G0, lam, rho=0.0):
    G = G0.copy(); d = np.diag(G0).copy()
    G[np.diag_indices_from(G)] += lam + rho * d
    c, info = lapack.spotrf(G, lower=0, overwrite_a=1); assert info == 0
    P, info = lapack.spotri(c, lower=0, overwrite_c=1); assert info == 0
    n = len(P)
    for s in range(0, n, 2048):                      # 상삼각 → 대칭 복원 (제자리)
        e = min(s + 2048, n)
        P[s:e, :s] = P[:s, s:e].T
        blk = P[s:e, s:e]; iu = np.triu_indices(e - s, 1); blk.T[iu] = blk[iu]
    P /= -np.diag(P).copy()                           # 열마다 -P_jj 로 나눔
    P[np.diag_indices_from(P)] = 0
    return P

def setup(train, **kw):
    tr, va = split_per_user(train, **kw); gt = gt_from_df(va)
    X = to_csr(tr); users = np.fromiter(gt.keys(), dtype=np.int32)
    return X, users, gt, (X.T @ X).toarray().astype(np.float32)

def run(tag, X, users, gt, G0, lam, rho=0.0):
    t0 = time.time(); B = fit(G0, lam, rho)
    recs = topk_batched(lambda us: X[us] @ B, users, X)
    r = recall_at_k(recs, gt)
    print(f"{tag:26s} lam={lam:<6g} rho={rho:<4g} Recall@20 = {r:.5f}  ({time.time()-t0:.0f}s)")
    return r

train = load_train()
X, users, gt, G0 = setup(train)
print("== 1) lambda 탐색 (random, seed 42)")
res = {lam: run("random/42", X, users, gt, G0, lam) for lam in (300, 600, 1000, 1500, 2500, 4000)}
best = max(res, key=res.get)
print(f"-> best lambda = {best}")
print("== 2) 인기도 비례 정규화 (EDLAE식)")
for lam, rho in ((best, 0.1), (best, 0.3), (best / 2, 0.5), (best / 2, 1.0)):
    run("random/42", X, users, gt, G0, lam, rho)
del G0
print("== 3) 견고성: 다른 시드 / 최근 10% 분할")
for kw, tag in (({"seed": 0}, "random/0"), ({"seed": 7}, "random/7"), ({"mode": "temporal"}, "temporal")):
    Xs, us, g, G = setup(train, **kw)
    for lam in sorted({300, best}):
        run(tag, Xs, us, g, G, lam)
    del G
