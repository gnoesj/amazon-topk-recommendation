"""Candidate injection WITHOUT ranker retraining, fold 42 local (B users).

Build fold 42 B users with the V13 builder (V12's 17+1 sources + FREEDOM-R top-50), in user chunks to keep RAM low.
Score both arms with the saved V12 local rankers (xgb 2 seeds + mlp 5 seeds, 0.6/0.4 = V12 decision):
  v12 arm = rows from V12's sources only (= V12 pool), v13 arm = + FREEDOM-R-only rows.
Paired Recall@20 comparison on B users. Stops itself if system RAM >= LIMIT %.

    python inject42.py <repo V13 folder> <outputs dir> [--chunks 6] [--limit 85]
"""
import argparse
import ctypes
import gc
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("v13dir")
ap.add_argument("outdir")
ap.add_argument("--chunks", type=int, default=6)
ap.add_argument("--limit", type=float, default=85.0)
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


PEAK = [0.0]


def watchdog():
    while True:
        p = ram_pct()
        PEAK[0] = max(PEAK[0], p)
        if p >= args.limit:
            print(f"RAM {p:.1f}% >= {args.limit}% -> stopping this probe only", flush=True)
            os._exit(3)
        time.sleep(1)


threading.Thread(target=watchdog, daemon=True).start()
V13 = Path(args.v13dir)
repo = V13.parents[1]
sys.path.insert(0, str(repo))
import src.config as SC  # noqa: E402

SC.OUTPUT_DIR = Path(args.outdir)
sys.path.insert(0, str(V13))
import torch  # noqa: E402
import xgboost as xgb  # noqa: E402

import v13cfg as C  # noqa: E402
import features as FT  # noqa: E402
import multifold as MF  # noqa: E402
import nn_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402
import v13cand as V  # noqa: E402
from gnoesj_features import log  # noqa: E402
from l3ae import L3AE, semantic_matrix  # noqa: E402
from qwen_emb import load_qwen_embeddings  # noqa: E402

from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

t0 = time.time()
OUT = Path(args.outdir)
D = OUT / "V12_local"
C.mkdirs()
fr = C.emb_path("fr", "o42")
if not fr.exists():
    shutil.copyfile(OUT / "V10_freedom" / "emb_o42.npz", fr)  # V12 used V10's FREEDOM embeddings for fr_s/fr_rank
log(f"start, RAM {ram_pct():.1f}%")

train = load_train()
hist, va = split_per_user(train, seed=42)
_, A, B = C.users_AB()
p_fr, p_frr = V.ensure_freedom("o42", hist)
M = FT.load_M()
S_q = semantic_matrix(C.LF_L3, E=load_qwen_embeddings("4B"))
l3 = L3AE(hist, S=S_q)
del S_q
torch.cuda.empty_cache()
fU, fI = V.load_emb(p_frr)
b = V.BuilderV13(hist, M, l3.B, fU, fI, vae_epochs=C.VAE_EPOCHS)
log(f"builder ready ({time.time() - t0:.0f}s), RAM {ram_pct():.1f}% (peak {PEAK[0]:.1f}%)")

xm = []
for s in (42, 43):
    m = xgb.Booster()
    m.load_model(D / f"xgb_s{s}.json")
    xm.append((m, int((D / f"xgb_s{s}.trees").read_text())))
feats = xm[0][0].feature_names
prep = pd.read_pickle(D / "mlp_prep.pkl")
mm = [NN.load(D / f"mlp_s{s}.pt", prep.dim) for s in (42, 43, 44, 45, 46)]


def predict(H):
    Xf = H[feats].to_numpy(np.float32)
    d = xgb.DMatrix(Xf, feature_names=list(feats))
    px = sum(MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE) for m, nt in xm) / len(xm)
    Xt = prep.transform(Xf)
    pm = sum(MF.calibrate(NN.predict([m], Xt), MF.NEG_RATE * 0.5) for m in mm) / len(mm)
    return (0.6 * px + 0.4 * pm).astype(np.float32)


keep = {a: [] for a in C.ARMS}
for k, ub in enumerate(np.array_split(B, args.chunks)):
    t = time.time()
    F = b.build(ub)
    X = b.X
    F = FT.label(F, va)
    u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
    F["l3q_rank"] = V.score_rank(l3.scores, u, i)[1]
    F["frr_rank"] = V.score_rank(V.emb_fn(p_frr, X), u, i)[1]
    F["fr_s"], F["fr_rank"] = V.score_rank(V.emb_fn(p_fr, X), u, i)
    torch.cuda.empty_cache()
    src = F["src"].to_numpy().astype(np.uint32)
    for arm in C.ARMS:
        H = F[V.arm_mask(src, arm)].reset_index(drop=True)
        H = FT.add_rank_features(H, R.RANKED)
        keep[arm].append(pd.DataFrame({"u": H["user_id"].to_numpy(np.int32), "i": H["item_id"].to_numpy(np.int32),
                                       "y": H["y"].to_numpy(np.int8), "p": predict(H)}))
        del H
        gc.collect()
    frr_only = ~V.arm_mask(src, "v12")
    log(f"chunk {k + 1}/{args.chunks}: {len(ub):,} users, {len(F):,} rows, FREEDOM-R-only {frr_only.sum() / len(ub):.1f}/user "
        f"(GT {int((F['y'].to_numpy()[frr_only] == 1).sum())}) — {time.time() - t:.0f}s, RAM {ram_pct():.1f}% (peak {PEAK[0]:.1f}%)")
    del F, X, src
    gc.collect()

gt_n = va.groupby("user_id").size()
den = np.minimum(gt_n.reindex(B).to_numpy(), 20).astype(float)
pos = {u: k for k, u in enumerate(B)}


def per_user_hits(P):
    o = np.lexsort((-P["p"].to_numpy(), P["u"].to_numpy()))
    uo = P["u"].to_numpy()[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    r = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    top = o[r < 20]
    yy = P["y"].to_numpy()[top] == 1
    return np.bincount(np.array([pos[x] for x in P["u"].to_numpy()[top][yy]]), minlength=len(B)).astype(float)


H = {a: per_user_hits(pd.concat(keep[a], ignore_index=True)) for a in C.ARMS}
for a in C.ARMS:
    log(f"arm {a}: Recall@20 {H[a].sum() / den.sum():.5f}")
g = H["v13"] - H["v12"]
rng = np.random.default_rng(1)
bs = np.array([g[rng.integers(0, len(g), len(g))].sum() for _ in range(2000)])
log(f"v13 - v12 (no retraining): {g.sum():+.0f} hits ({(H['v13'].sum() / H['v12'].sum() - 1) * 100:+.2f}%), "
    f"95% CI [{np.percentile(bs, 2.5):+.0f}, {np.percentile(bs, 97.5):+.0f}], P(gain>0) {(bs > 0).mean():.3f}; "
    f"total {(time.time() - t0) / 60:.1f} min, RAM peak {PEAK[0]:.1f}%")
pd.concat(keep["v13"], ignore_index=True).to_pickle(OUT / "inject42_v13.pkl")
