"""잠재 요인 모델 — 담당: gnoesj (최재성)

강의 연결
  - PureSVD (L15 "Simple Method: SVD"): X ≈ U Σ Vᵀ (빈칸=0으로 보고 truncated SVD), score(u) = X_u V Vᵀ
  - BPR-MF  (L16 Bayesian Personalized Ranking): 본 아이템 i가 안 본 아이템 j보다 점수가 높도록
            max Σ log σ(x_ui − x_uj) − λ‖Θ‖²,  x_ui = p_u·q_i + b_i  (negative sampling)

    python scripts/gnoesj_mf.py svd --ks 64 128 256 512
    python scripts/gnoesj_mf.py bpr --dim 128 --epochs 60
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, N_USERS, SEED  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def fit_puresvd(X: sp.csr_matrix, k: int) -> np.ndarray:
    """반환: V (items x k)."""
    _, _, vt = svds(X.astype(np.float32), k=k, random_state=SEED)
    return vt.T.astype(np.float32)


def puresvd_score_fn(X, V):
    return lambda users: (X[users] @ V) @ V.T


def fit_bpr(X: sp.csr_matrix, dim=128, epochs=60, lr=5e-3, reg=1e-5, batch=8192, seed=SEED, eval_fn=None,
            eval_every=10):
    """반환: (P users x dim, Q items x dim, b items). eval_fn(score_fn)이 있으면 중간 점수 출력."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xc = X.tocoo()
    u_all, i_all = Xc.row.astype(np.int64), Xc.col.astype(np.int64)
    P = torch.nn.Parameter(torch.randn(N_USERS, dim) * 0.01)
    Q = torch.nn.Parameter(torch.randn(N_ITEMS, dim) * 0.01)
    b = torch.nn.Parameter(torch.zeros(N_ITEMS))
    opt = torch.optim.Adam([P, Q, b], lr=lr)
    for ep in range(1, epochs + 1):
        t, tot = time.time(), 0.0
        perm = rng.permutation(len(u_all))
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            u = torch.from_numpy(u_all[idx])
            i = torch.from_numpy(i_all[idx])
            j = torch.from_numpy(rng.integers(0, N_ITEMS, len(idx)))
            pu, qi, qj = P[u], Q[i], Q[j]
            x = (pu * (qi - qj)).sum(1) + b[i] - b[j]
            loss = -torch.nn.functional.logsigmoid(x).mean() + reg * (pu.square().sum() + qi.square().sum()
                                                                      + qj.square().sum()) / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if eval_fn and (ep % eval_every == 0 or ep == epochs):
            Pn, Qn, bn = P.detach().numpy(), Q.detach().numpy(), b.detach().numpy()
            print(f"  epoch {ep:>3}  loss={tot / len(perm):.4f}  Recall@20={eval_fn(lambda us: Pn[us] @ Qn.T + bn):.5f}"
                  f"  ({time.time() - t:.1f}s/epoch)", flush=True)
    return P.detach().numpy(), Q.detach().numpy(), b.detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["svd", "bpr"])
    ap.add_argument("--ks", type=int, nargs="+", default=[64, 128, 256, 512])
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--reg", type=float, default=1e-5)
    args = ap.parse_args()

    tr, va = split_per_user(load_train())
    gt = gt_from_df(va)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    X = to_csr(tr)

    def evaluate(score_fn):
        return recall_at_k(topk_batched(score_fn, users, X), gt)

    if args.model == "svd":
        for k in args.ks:
            t = time.time()
            V = fit_puresvd(X, k)
            print(f"PureSVD k={k:<4} Recall@20 = {evaluate(puresvd_score_fn(X, V)):.5f}  ({time.time() - t:.0f}s)",
                  flush=True)
    else:
        print(f"BPR-MF dim={args.dim} lr={args.lr} reg={args.reg}")
        fit_bpr(X, args.dim, args.epochs, args.lr, args.reg, eval_fn=evaluate)


if __name__ == "__main__":
    main()
