"""논문 기법 3종(EASE, RP3beta, GF-CF)의 로컬 Recall@20 확인. usage: python -I paper_probe.py <repo>"""
import sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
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
from sean237333_probe_split import itemknn

train = load_train(); tr, va = split_per_user(train); gt = gt_from_df(va)
users = np.fromiter(gt.keys(), dtype=np.int32); X = to_csr(tr)
def ev(name, fn, t0):
    r = recall_at_k(topk_batched(fn, users, X), gt)
    print(f"{name:34s} Recall@20 = {r:.5f}   ({time.time()-t0:.0f}s)")

t0 = time.time(); ev("ItemKNN (기준)", itemknn(tr), t0)

# RP3beta (Paudel et al., TiiS 2017)
du = np.asarray(X.sum(1)).ravel(); di = np.asarray(X.sum(0)).ravel()
Pui = sp.diags(1 / du) @ X; Piu = sp.diags(1 / di) @ X.T
for alpha, beta in ((1.0, 0.0), (1.0, 0.3), (1.0, 0.6), (0.7, 0.4)):
    t0 = time.time()
    W = (Piu.power(alpha) @ Pui.power(alpha)).tocsr(); W.setdiag(0); W.eliminate_zeros()
    W = (W @ sp.diags(di ** -beta)).astype(np.float32).tocsr()
    ev(f"RP3beta a={alpha} b={beta}", lambda us, W=W: (X[us] @ W).toarray(), t0)

# GF-CF (Shen et al., CIKM 2021): 선형 필터 + 이상적 저역 통과 필터
t0 = time.time()
Rn = (sp.diags(du ** -0.5) @ X @ sp.diags(di ** -0.5)).tocsr()
L = (Rn.T @ Rn).astype(np.float32).tocsr()
ev("GF-CF 선형 필터만", lambda us: (Rn[us] @ L).toarray(), t0)
t0 = time.time()
_, _, vt = svds(Rn.astype(np.float64), k=256); V = vt.T.astype(np.float32)
dih, dimh = (di ** 0.5).astype(np.float32), (di ** -0.5).astype(np.float32)
for a in (0.3, 1.0):
    ev(f"GF-CF (k=256, a={a})", lambda us, a=a: (Rn[us] @ L).toarray() + a * ((((X[us] @ sp.diags(dimh)) @ V) @ V.T) * dih), t0)

# EASE (Steck, WWW 2019): B = I - P / diag(P),  P = (XᵀX + λI)⁻¹
G0 = (X.T @ X).toarray().astype(np.float32)
for lam in (100.0, 300.0):
    t0 = time.time()
    G = G0.copy(); G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G); del G
    B = P / (-np.diag(P)); B[np.diag_indices_from(B)] = 0; del P
    ev(f"EASE lambda={lam:.0f}", lambda us, B=B: X[us] @ B, t0); del B
