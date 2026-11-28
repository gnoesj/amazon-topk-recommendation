"""AlphaRec probe (Sheng et al., ICLR 2025: "Language Representations Can be What Recommenders Need").

Item rep = MLP(LLM text embedding), user rep = MLP(mean LLM embedding of history), LightGCN propagation,
InfoNCE on cosine scores. LLM embeddings = our Qwen3-Embedding-4B item vectors (already computed, V12).

fold 42 local split, same A/B users as V12/V13 probes.
  1) standalone Recall@20 on B users (A users for early stopping)
  2) re-rank of V12 local predictions (0.6 xgb + 0.4 mlp, V12 decision) top-100 with AlphaRec score,
     weights cross-fitted on B halves, paired bootstrap.

    python alpharec_probe.py <V12 working copy> [--epochs 60] [--dim 128] [--tau 0.15]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--dim", type=int, default=128)
ap.add_argument("--hidden", type=int, default=1024)
ap.add_argument("--tau", type=float, default=0.15)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--nneg", type=int, default=1024)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--save", default="")
args = ap.parse_args()

W = Path(args.work)
sys.path.insert(0, str(W))
from src.config import N_ITEMS, N_USERS, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

OUT = W / "outputs"
dev = "cuda"
torch.manual_seed(0)
np.random.seed(0)
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{time.time() - T0:5.0f}s]", *a, flush=True)


tr, va = split_per_user(load_train(), seed=SEED)
gt = {int(k): set(v) for k, v in gt_from_df(va).items()}
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
log(f"split: tr {len(tr):,}, va {len(va):,}, A {len(A):,}, B {len(B):,}")


def recall_from_top(top, us):
    h = d = 0
    for t, u in zip(top, us):
        g = gt[int(u)]
        h += len(g.intersection(t.tolist()))
        d += min(len(g), 20)
    return h / d


# ── inputs ──
Z = np.load(OUT / "kwonyeonghun_item_qwen3emb_4B.npy").astype(np.float32)
Z /= np.linalg.norm(Z, axis=1, keepdims=True)
du = np.asarray(X.sum(1)).ravel()
di = np.asarray(X.sum(0)).ravel()
Zu = np.asarray(sp.diags(1 / np.maximum(du, 1)) @ X @ Z, dtype=np.float32)
Zu /= np.maximum(np.linalg.norm(Zu, axis=1, keepdims=True), 1e-8)
Zi_t, Zu_t = torch.from_numpy(Z).to(dev), torch.from_numpy(Zu).to(dev)
del Zu
Rn = (sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ X @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))).tocoo()


def to_t(m):
    m = m.tocoo()
    return torch.sparse_coo_tensor(np.vstack([m.row, m.col]), m.data.astype(np.float32), m.shape).coalesce().to(dev)


R_t, RT_t = to_t(Rn), to_t(Rn.T)
Xmask = None
log(f"inputs ready: Z {Z.shape}")


class Alpha(nn.Module):
    def __init__(s):
        super().__init__()
        s.mlp = nn.Sequential(nn.Linear(Z.shape[1], args.hidden), nn.LeakyReLU(), nn.Linear(args.hidden, args.dim))

    def forward(s):
        eu, ei = s.mlp(Zu_t), s.mlp(Zi_t)
        ou, oi = [eu], [ei]
        for _ in range(args.layers):
            eu, ei = torch.sparse.mm(R_t, ei), torch.sparse.mm(RT_t, eu)
            ou.append(eu)
            oi.append(ei)
        return torch.stack(ou).mean(0), torch.stack(oi).mean(0)


model = Alpha().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
pu = torch.from_numpy(tr.user_id.to_numpy().astype(np.int64)).to(dev)
pi = torch.from_numpy(tr.item_id.to_numpy().astype(np.int64)).to(dev)


@torch.no_grad()
def topk_for(us, k=20):
    model.eval()
    eu, ei = model()
    eu, ei = F.normalize(eu, dim=1), F.normalize(ei, dim=1)
    out = []
    for s in range(0, len(us), 4096):
        ub = us[s:s + 4096]
        S = eu[torch.from_numpy(ub.astype(np.int64)).to(dev)] @ ei.T
        S[torch.from_numpy(X[ub].toarray()).to(dev) > 0] = -1e9
        out.append(torch.topk(S, k, dim=1).indices.cpu().numpy())
    model.train()
    return np.concatenate(out)


best, best_ep, best_state = -1, 0, None
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(len(pu), device=dev)
    tot = 0.0
    for s in range(0, len(perm), args.batch):
        b = perm[s:s + args.batch]
        eu, ei = model()
        u = F.normalize(eu[pu[b]], dim=1)
        p = F.normalize(ei[pi[b]], dim=1)
        n = F.normalize(ei[torch.randint(0, N_ITEMS, (args.nneg,), device=dev)], dim=1)
        pos = (u * p).sum(1, keepdim=True) / args.tau
        neg = (u @ n.T) / args.tau
        loss = -(pos.squeeze(1) - torch.logsumexp(torch.cat([pos, neg], 1), 1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(b)
    if ep % 5 == 0 or ep == args.epochs:
        rA = recall_from_top(topk_for(A), A)
        log(f"epoch {ep}: loss {tot / len(perm):.4f}, A Recall@20 {rA:.5f}")
        if rA > best:
            best, best_ep = rA, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= 15:
            break

model.load_state_dict(best_state)
rB = recall_from_top(topk_for(B), B)
log(f"best epoch {best_ep}: A {best:.5f}, B Recall@20 {rB:.5f}  (refs on B: EASE l300 ~0.0478, FREEDOM 0.04650, L3AE-Qwen ~+15% over FREEDOM)")

with torch.no_grad():
    model.eval()
    eu, ei = model()
    EU, EI = F.normalize(eu, dim=1), F.normalize(ei, dim=1)
if args.save:
    np.savez(args.save, U=EU.cpu().numpy(), I=EI.cpu().numpy())

# ── re-rank V12 local top-100 ──
z = np.load(OUT / "V12_local" / "pred12.npz")
cu, ci = z["u"].astype(np.int64), z["i"].astype(np.int64)
pv = (0.6 * z["xgb"] + 0.4 * z["mlp"]).astype(np.float64)
o = np.lexsort((-pv, cu))
cu, ci, pv = cu[o], ci[o], pv[o]
first = np.r_[0, np.flatnonzero(cu[1:] != cu[:-1]) + 1]
rk = np.arange(len(cu)) - np.repeat(first, np.diff(np.r_[first, len(cu)]))
keep = rk < 100
cu, ci, pv, rk = cu[keep], ci[keep], pv[keep], rk[keep]
sa = np.empty(len(cu), np.float32)
with torch.no_grad():
    for s in range(0, len(cu), 1 << 20):
        a = torch.from_numpy(cu[s:s + (1 << 20)]).to(dev)
        b = torch.from_numpy(ci[s:s + (1 << 20)]).to(dev)
        sa[s:s + (1 << 20)] = (EU[a] * EI[b]).sum(1).cpu().numpy()
y = np.array([int(i) in gt[int(u)] for u, i in zip(cu, ci)], dtype=np.int8)
nu = len(np.unique(cu))
log(f"V12 top-100: {nu:,} users, GT inside {y.sum():,} / {sum(min(len(gt[int(u)]), 20) for u in B):,}")

# within-user z-score of the AlphaRec score
uid, inv = np.unique(cu, return_inverse=True)
m = np.bincount(inv, sa) / np.bincount(inv)
sd = np.sqrt(np.maximum(np.bincount(inv, sa ** 2) / np.bincount(inv) - m ** 2, 1e-12))
az = (sa - m[inv]) / sd[inv]
lp = np.log(np.clip(pv, 1e-9, None)) - np.log1p(-np.clip(pv, 0, 1 - 1e-9))
den = {int(u): min(len(gt[int(u)]), 20) for u in uid}


def per_user_hits(score):
    oo = np.lexsort((-score, cu))
    r2 = np.arange(len(cu)) - np.repeat(first2, np.diff(np.r_[first2, len(cu)]))
    top = np.zeros(len(cu), bool)
    top[oo[r2 < 20]] = True
    return np.bincount(inv, y * top, minlength=len(uid))


first2 = np.r_[0, np.flatnonzero(cu[1:] != cu[:-1]) + 1]
dvec = np.array([den[int(u)] for u in uid], dtype=np.float64)
h0 = per_user_hits(lp)
log(f"baseline V12 local Recall@20 (B, 0.6xgb+0.4mlp): {h0.sum() / dvec.sum():.5f}")
half = np.random.default_rng(7).random(len(uid)) < 0.5
ws = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
H = {w: per_user_hits(lp + w * az) for w in ws}
for w in ws:
    log(f"  w={w}: Recall {H[w].sum() / dvec.sum():.5f} ({(H[w].sum() / h0.sum() - 1) * 100:+.2f}%)")
# cross-fit: choose w on one half, apply to the other
cf = np.zeros(len(uid))
for side in (half, ~half):
    wb = max(ws, key=lambda w: H[w][~side].sum())
    cf[side] = H[wb][side]
    log(f"  cross-fit: chosen w={wb} on the other half")
g = cf - h0
rng = np.random.default_rng(1)
bs = np.array([g[rng.integers(0, len(g), len(g))].sum() for _ in range(2000)])
log(f"cross-fit Recall {cf.sum() / dvec.sum():.5f} vs {h0.sum() / dvec.sum():.5f}: {(cf.sum() / h0.sum() - 1) * 100:+.2f}%, "
    f"95% CI hits [{np.percentile(bs, 2.5):+.0f}, {np.percentile(bs, 97.5):+.0f}], P(gain>0) {(bs > 0).mean():.3f}")
