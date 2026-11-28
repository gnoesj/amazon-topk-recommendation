"""BM25 probe (fold 42 local, same A/B users and protocol as alpharec_probe.py / cand_probe_emb.py). CPU only.

Item document = item text (variants below). User query = terms of the user's history items (count over items).
score(u, i) = Σ_t q(u,t) · idf(t) · tf(t,i)(k1+1) / (tf(t,i) + k1(1 − b + b·|i|/avgdl)),  q = count or log1p(count).
  1) pick the variant on A users (standalone Recall@20); report B, with TF-IDF→LSA (existing feature) as reference
  2) outside-V12-pool top-50/100: precision vs V12 pool precision (need ≳1.3x to be a useful candidate source)
  3) re-rank V12 local top-100 (0.6 xgb + 0.4 mlp) with logit + w·z(BM25), w cross-fitted over B halves, paired bootstrap

    python bm25_probe.py <V12 working copy> [--limit 86]
"""
import argparse
import ctypes
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("--limit", type=float, default=86.0)
args = ap.parse_args()


class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def ram_pct():
    m = MEMSTAT()
    m.dwLength = ctypes.sizeof(MEMSTAT)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return 100.0 * (1 - m.ullAvailPhys / m.ullTotalPhys)


def watchdog():
    while True:
        p = ram_pct()
        if p >= args.limit:
            print(f"RAM {p:.1f}% >= {args.limit}% -> stopping this probe only (V13 run has priority)", flush=True)
            os._exit(3)
        time.sleep(1)


threading.Thread(target=watchdog, daemon=True).start()
W = Path(args.work)
sys.path.insert(0, str(W))
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

from src.config import N_ITEMS, N_USERS, SEED  # noqa: E402
from src.data import load_item_meta, load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

OUT = W / "outputs"
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{time.time() - T0:4.0f}s]", *a, flush=True)


tr, va = split_per_user(load_train(), seed=SEED)
gt = {int(k): set(v) for k, v in gt_from_df(va).items()}
users = np.array(sorted(gt))
A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
X.data[:] = 1.0
X.sum_duplicates()
X.data[:] = 1.0
log(f"split: A {len(A):,}, B {len(B):,}")

meta = load_item_meta(["title", "categories", "store", "features", "details"]).sort_values("item_id")
assert (meta["item_id"].to_numpy() == np.arange(N_ITEMS)).all()
cats = meta["categories"].map(lambda c: " ".join(c[1:]) if isinstance(c, list) else "")
base = meta["title"].fillna("") + " " + cats + " " + meta["store"].fillna("")
feat = meta["features"].map(lambda f: " ".join(f) if isinstance(f, list) else "")
dept = meta["details"].map(lambda d: (d or {}).get("Department", "") if isinstance(d, dict) else "")
TEXTS = {"title+cat+store": base, "+features+dept": base + " " + feat + " " + dept}


def bm25_docs(text, k1, b):
    C = CountVectorizer(min_df=2, max_df=0.5, stop_words="english", token_pattern=r"(?u)\b\w+\b",
                        dtype=np.float32).fit_transform(text).tocsr()
    df = np.asarray((C > 0).sum(0)).ravel()
    idf = np.log1p((N_ITEMS - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(C.sum(1)).ravel()
    norm = k1 * (1 - b + b * dl / dl.mean())
    Cc = C.tocoo()
    w = idf[Cc.col] * Cc.data * (k1 + 1) / (Cc.data + norm[Cc.row])
    D = sp.csr_matrix((w.astype(np.float32), (Cc.row, Cc.col)), shape=C.shape)
    P = (C > 0).astype(np.float32).tocsr()  # term presence per item, for the user query
    return D, P


def scores_for(us, D, P, qlog):
    Q = (X[us] @ P).tocsr()  # user x term: number of history items containing the term
    if qlog:
        Q.data = np.log1p(Q.data)
    return np.asarray((D @ Q.T.toarray()).T, dtype=np.float32)  # sparse(items x terms) @ dense(terms x users)


def topk(us, D, P, qlog, k=20, bs=1024):
    out = []
    for s in range(0, len(us), bs):
        ub = us[s:s + bs]
        S = scores_for(ub, D, P, qlog)
        Xb = X[ub]
        S[np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        out.append(np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), 1), 1))
    return np.concatenate(out)


def recall(top, us):
    h = d = 0
    for t, u in zip(top, us):
        g = gt[int(u)]
        h += len(g.intersection(t[:20].tolist()))
        d += min(len(g), 20)
    return h / d


# ── 1) choose variant on A ──
res = {}
for tname, text in TEXTS.items():
    for k1, b in ((1.2, 0.75), (1.2, 0.3)):
        D, P = bm25_docs(text, k1, b)
        for qlog in (False, True):
            name = f"{tname} k1={k1} b={b} q={'log' if qlog else 'cnt'}"
            res[name] = (recall(topk(A, D, P, qlog), A), tname, k1, b, qlog)
            log(f"A Recall@20 {res[name][0]:.5f}  {name}  (terms {D.shape[1]:,})")
best = max(res, key=lambda k: res[k][0])
_, tname, k1, b, qlog = res[best]
D, P = bm25_docs(TEXTS[tname], k1, b)
log(f"best on A: {best}")

# LSA reference (existing gnoesj feature: user = mean of history LSA vectors, cosine)
import pandas as pd  # noqa: E402

L = pd.read_pickle(OUT / "gnoesj_meta_arrays.pkl")["lsa"]
topL = []
for s in range(0, len(B), 2048):
    ub = B[s:s + 2048]
    Xb = X[ub]
    U = Xb @ L
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
    S = U @ L.T
    S[np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices] = -np.inf
    topL.append(np.argsort(-S, 1)[:, :20])
log(f"[B] reference LSA (TF-IDF→SVD 256) Recall@20 {recall(np.concatenate(topL), B):.5f}")

# ── 2) B: standalone, outside-pool precision; collect BM25 score for V12 top-100 rows ──
z = np.load(OUT / "V12_local" / "pred12.npz")
cu, ci = z["u"].astype(np.int64), z["i"].astype(np.int64)
pv = (0.6 * z["xgb"] + 0.4 * z["mlp"]).astype(np.float64)
del z
pool = np.sort(cu * 100000 + ci)
gtkey = np.sort(np.array([u * 100000 + j for u in B for j in gt[int(u)]], np.int64))
in_pool_gt = np.isin(gtkey, pool).sum()
base_prec = in_pool_gt / len(pool)
ngt = len(gtkey)
o = np.lexsort((-pv, cu))
cu, ci, pv = cu[o], ci[o], pv[o]
first = np.r_[0, np.flatnonzero(cu[1:] != cu[:-1]) + 1]
rk = np.arange(len(cu)) - np.repeat(first, np.diff(np.r_[first, len(cu)]))
keep = rk < 100
cu, ci, pv = cu[keep], ci[keep], pv[keep]
del pool, o, rk, keep, first
sb = np.empty(len(cu), np.float32)
tops = []
for s in range(0, len(B), 1024):
    ub = B[s:s + 1024]
    S = scores_for(ub, D, P, qlog)
    Xb = X[ub]
    S[np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices] = -np.inf
    part = np.argpartition(-S, 100, axis=1)[:, :100]
    tops.append(np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), 1), 1))
    m = (cu >= ub[0]) & (cu <= ub[-1])
    sb[m] = S[np.searchsorted(ub, cu[m]), ci[m]]
tp = np.concatenate(tops)
log(f"[B] BM25 standalone Recall@20 {recall(tp, B):.5f}  ({best})")
pool = np.sort(np.load(OUT / "V12_local" / "pred12.npz")["u"].astype(np.int64) * 100000
               + np.load(OUT / "V12_local" / "pred12.npz")["i"])
for N in (20, 50, 100):
    keys = (B[:, None].astype(np.int64) * 100000 + tp[:, :N]).ravel()
    new = ~np.isin(keys, pool)
    hit = np.isin(keys[new], gtkey).sum()
    log(f"  top{N}: outside V12 pool {new.sum() / len(B):.1f}/user, GT {hit}, precision {hit / max(new.sum(), 1):.4%} "
        f"= {hit / max(new.sum(), 1) / base_prec:.2f}x pool (pool {base_prec:.4%}); ceiling +{hit / ngt:.2%}")
del pool

# ── 3) re-rank V12 top-100 ──
y = np.isin(cu * 100000 + ci, gtkey).astype(np.int8)
uid, inv = np.unique(cu, return_inverse=True)
m_ = np.bincount(inv, sb) / np.bincount(inv)
sd = np.sqrt(np.maximum(np.bincount(inv, sb.astype(np.float64) ** 2) / np.bincount(inv) - m_ ** 2, 1e-12))
bz = (sb - m_[inv]) / sd[inv]
lp = np.log(np.clip(pv, 1e-9, None)) - np.log1p(-np.clip(pv, 0, 1 - 1e-9))
dvec = np.array([min(len(gt[int(u)]), 20) for u in uid], float)
first2 = np.r_[0, np.flatnonzero(cu[1:] != cu[:-1]) + 1]


def per_user_hits(score):
    oo = np.lexsort((-score, cu))
    r2 = np.arange(len(cu)) - np.repeat(first2, np.diff(np.r_[first2, len(cu)]))
    top = np.zeros(len(cu), bool)
    top[oo[r2 < 20]] = True
    return np.bincount(inv, y * top, minlength=len(uid))


h0 = per_user_hits(lp)
log(f"[B] V12 local Recall@20 (top-100 re-rank base) {h0.sum() / dvec.sum():.5f}")
ws = [0, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5]
H = {w: per_user_hits(lp + w * bz) for w in ws}
for w in ws:
    log(f"  w={w}: {H[w].sum() / dvec.sum():.5f} ({(H[w].sum() / h0.sum() - 1) * 100:+.2f}%)")
half = np.random.default_rng(7).random(len(uid)) < 0.5
cf = np.zeros(len(uid))
for side in (half, ~half):
    wb = max(ws, key=lambda w: H[w][~side].sum())
    cf[side] = H[wb][side]
    log(f"  cross-fit: w={wb} chosen on the other half")
g = cf - h0
rng = np.random.default_rng(1)
bs = np.array([g[rng.integers(0, len(g), len(g))].sum() for _ in range(2000)])
log(f"cross-fit {cf.sum() / dvec.sum():.5f} vs {h0.sum() / dvec.sum():.5f}: {(cf.sum() / h0.sum() - 1) * 100:+.2f}%, "
    f"95% CI hits [{np.percentile(bs, 2.5):+.0f}, {np.percentile(bs, 97.5):+.0f}], P(gain>0) {(bs > 0).mean():.3f}")
log(f"done, RAM now {ram_pct():.1f}%")
