"""L3AE vs L3AE with EDLAE-style (Steck 2020) item-specific dropout regularisation, fold 42 local.

L3AE (V12):   B = P (G + γS), zero-diag corrected, P = (G + (λ+γ) I)^-1,  S = EASE(EEᵀ, λF=3) from Qwen3-4B text
L3AE-D:       same, but λ I → diag(λ0 + p/(1-p)·diag(G))   (emphasised-denoising dropout p)
EASE / EDLAE: γ = 0 references.
Choose on A users (Recall@20), report B users; then outside-V12-pool precision of the best variant (same protocol as V13 probe).

    python edlae_probe.py <V12 working copy>
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

W = Path(sys.argv[1])
sys.path.insert(0, str(W))
from src.config import N_ITEMS, N_USERS, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

OUT = W / "outputs"
dev = "cuda"
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{time.time() - T0:4.0f}s]", *a, flush=True)


tr, va = split_per_user(load_train(), seed=SEED)
gt = {int(k): set(v) for k, v in gt_from_df(va).items()}
users = np.array(sorted(gt))
A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
G = torch.from_numpy((X.T @ X).toarray()).to(dev)
dG = G.diagonal().clone()


def inv_spd(M):
    L = torch.linalg.cholesky(M)
    P = torch.cholesky_inverse(L)
    del L
    return P


def solve(lam0, p, gam, S):
    A_ = G.clone()
    A_.diagonal().add_(lam0 + gam + (p / (1 - p)) * dG if p > 0 else lam0 + gam)
    P = inv_spd(A_)
    del A_
    M = P @ (G + gam * S) if gam > 0 else P @ G
    Bm = M - P * (M.diagonal() / P.diagonal())[None, :]
    del M, P
    Bm.fill_diagonal_(0)
    torch.cuda.empty_cache()
    return Bm


@torch.no_grad()
def topk(Bm, us, k=20):
    out = []
    for s in range(0, len(us), 4096):
        ub = us[s:s + 4096]
        xs = torch.from_numpy(X[ub].toarray()).to(dev)
        Sc = xs @ Bm
        Sc[xs > 0] = -torch.inf
        out.append(torch.topk(Sc, k, dim=1).indices.cpu().numpy())
        del xs, Sc
    return np.concatenate(out)


def recall(top, us):
    h = d = 0
    for t, u in zip(top, us):
        g = gt[int(u)]
        h += len(g.intersection(t[:20].tolist()))
        d += min(len(g), 20)
    return h / d


E = torch.from_numpy(np.load(OUT / "kwonyeonghun_item_qwen3emb_4B.npy").astype(np.float32)).to(dev)
E = E / E.norm(dim=1, keepdim=True)
Sg = E @ E.T
del E
Sg.diagonal().add_(3.0)
Pq = inv_spd(Sg)
del Sg
S = Pq / (-Pq.diagonal())[None, :]
del Pq
S.fill_diagonal_(0)
torch.cuda.empty_cache()
log("semantic matrix ready")

res = {}
configs = [("EASE l300", 300, 0, 0), ("L3AE (V12) l500 g300", 500, 0, 300)]
configs += [(f"EDLAE l{l} p{p}", l, p, 0) for l, p in [(50, 0.25), (50, 0.5), (200, 0.33)]]
configs += [(f"L3AE-D l{l} p{p} g{g}", l, p, g) for l, p, g in
            [(50, 0.25, 300), (50, 0.5, 300), (200, 0.25, 300), (200, 0.5, 300), (50, 0.33, 600), (200, 0.33, 150), (500, 0.25, 300)]]
for name, l, p, g in configs:
    Bm = solve(l, p, g, S)
    rA = recall(topk(Bm, A), A)
    res[name] = (rA, l, p, g)
    log(f"{name}: A Recall@20 {rA:.5f}")
    del Bm

base = res["L3AE (V12) l500 g300"][0]
bestname = max((k for k in res if k.startswith("L3AE-D")), key=lambda k: res[k][0])
log(f"best L3AE-D on A: {bestname} ({(res[bestname][0] / base - 1) * 100:+.2f}% vs L3AE)")

z = np.load(OUT / "V12_local" / "pred12.npz")
cand = set((z["u"].astype(np.int64) * 100000 + z["i"]).tolist())
ngt = sum(len(gt[int(x)]) for x in B)
pool_prec = sum(1 for x in B for j in gt[int(x)] if (int(x) * 100000 + j) in cand) / len(z["u"])
for name in ("L3AE (V12) l500 g300", bestname):
    _, l, p, g = res[name]
    Bm = solve(l, p, g, S)
    tp = topk(Bm, B, 200)
    del Bm
    msg = f"[B] {name}: Recall@20 {recall(tp, B):.5f}"
    for lo, hi in ((0, 50), (0, 100), (100, 200)):
        new = hit = 0
        for t, x in zip(tp, B):
            for j in t[lo:hi].tolist():
                if (int(x) * 100000 + j) not in cand:
                    new += 1
                    hit += j in gt[int(x)]
        msg += f" | rank {lo + 1}-{hi} outside pool {new / len(B):.1f}/user {hit / max(new, 1) / pool_prec:.2f}x (+{hit / ngt:.2%})"
    log(msg)
log("done")
