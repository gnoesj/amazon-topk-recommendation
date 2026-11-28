"""Outside-V12-pool precision of embedding models' top-N (same protocol as V13 analysis/next_cand_probe.py).

    python cand_probe_emb.py <V12 working copy> name=path.npz [name=path.npz ...]
Each npz has U (users x d) and I (items x d); score = U @ I.T.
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
tr, va = split_per_user(load_train(), seed=SEED)
gt = {int(k): set(v) for k, v in gt_from_df(va).items()}
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
z = np.load(OUT / "V12_local" / "pred12.npz")
cand = set((z["u"].astype(np.int64) * 100000 + z["i"]).tolist())
ngt = sum(len(gt[int(x)]) for x in B)
in_c = sum(1 for x in B for j in gt[int(x)] if (int(x) * 100000 + j) in cand)
base = in_c / len(z["u"])
print(f"V12 pool: {len(z['u']) / len(B):.0f}/user, GT inside {in_c:,}/{ngt:,}, precision {base:.4%}", flush=True)

tops = {}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    e = np.load(path)
    U = torch.from_numpy(e["U"].astype(np.float32)).cuda()
    I = torch.from_numpy(e["I"].astype(np.float32)).cuda()
    out = []
    for s in range(0, len(B), 2048):
        ub = B[s:s + 2048]
        S = U[torch.from_numpy(ub.astype(np.int64)).cuda()] @ I.T
        S[torch.from_numpy(X[ub].toarray()).cuda() > 0] = -torch.inf
        out.append(torch.topk(S, 100, dim=1).indices.cpu().numpy())
    tp = np.concatenate(out)
    tops[name] = tp
    del U, I
    torch.cuda.empty_cache()
    for N in (20, 50, 100):
        new = hit = 0
        for t, x in zip(tp, B):
            for j in t[:N].tolist():
                if (int(x) * 100000 + j) not in cand:
                    new += 1
                    hit += j in gt[int(x)]
        print(f"  {name} top{N}: outside pool {new / len(B):.1f}/user, GT {hit}, precision {hit / max(new, 1):.4%} "
              f"({hit / max(new, 1) / base:.2f}x pool), ceiling +{hit / ngt:.2%}", flush=True)

names = list(tops)
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        for N in (50,):
            na, nb = names[a], names[b]
            new_a = new_both = hit_a_only = 0
            for ta, tb, x in zip(tops[na], tops[nb], B):
                sa = {j for j in ta[:N].tolist() if (int(x) * 100000 + j) not in cand}
                sb = {j for j in tb[:N].tolist() if (int(x) * 100000 + j) not in cand}
                new_a += len(sa)
                new_both += len(sa & sb)
                hit_a_only += len({j for j in sa - sb if j in gt[int(x)]})
            print(f"  overlap {na}∩{nb} top{N} outside pool: {new_both / len(B):.1f}/user of {new_a / len(B):.1f}; "
                  f"GT only in {na}: {hit_a_only}", flush=True)
