"""[V14 확인 실험] v12 / v13 (+FREEDOM-R 상위 50) / v14 (+FREEDOM-R 상위 50 + AlphaRec 상위 50) — 담당: kwonyeonghun (권영훈)

같은 fold 결과(분할 시드 42·1·2)를 세 갈래로 나눠 XGBoost(시드 2개)를 각각 다시 학습해 비교한다 (V13 v13_gate.py와 같은 방식).
  v12 = V12 후보, V12 특징 102개
  v13 = + FREEDOM-R 출처로만 들어온 후보, + s_frr·frr_rank (104개)
  v14 = + AlphaRec 출처로만 들어온 후보, + s_alp·alp_rank (106개)
  학습 = fold 42·1·2 A 유저 표본, 조기 종료 = fold 42 B 표본(그 갈래), 평가 = fold 42 B 유저 전체 후보 (분모 = 전체 정답)
판정(미리 정함): v12 대비 +0.6% 이상인 갈래 중 가장 높은 것을 본 실행 후보로 한다. 둘 다 미달이면 본 실행하지 않음.

V13 v13_build.py와 다른 점
  - RAM을 아끼려고 유저를 묶음(chunk)으로 나눠 만들고 묶음마다 저장 → 끊겨도 같은 명령으로 이어서 함.
  - FREEDOM(fr_s·fr_rank)은 V12가 쓴 V10 임베딩을 복사해 씀 (V12 특징 그대로; fold 42에서 V12 로컬 점수를 정확히 재현함).
  - AlphaRec(Sheng et al., ICLR 2025): Qwen3-Embedding-4B 상품 벡터 → MLP → LightGCN 2층, InfoNCE τ 0.15.
    fold마다 그 fold의 보이는 이력으로 35 에폭 고정 학습 (fold 42 A 유저로 고른 에폭; 정답으로 조기 종료하지 않음).

    python kwonyeonghun_v14_gate.py <V13 폴더> <outputs 폴더> [--chunk 1024] [--limit 85] [--stage all|build|gate]
"""
import argparse
import ctypes
import gc
import json
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ap = argparse.ArgumentParser()
ap.add_argument("v13dir")
ap.add_argument("outdir")
ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--limit", type=float, default=85.0)
ap.add_argument("--stage", choices=("all", "build", "gate"), default="all")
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
            print(f"RAM {p:.1f}% >= {args.limit}% -> 이 실험만 멈춤 (같은 명령으로 다시 실행하면 이어서 함)", flush=True)
            os._exit(3)
        time.sleep(1)


threading.Thread(target=watchdog, daemon=True).start()
V13 = Path(args.v13dir)
sys.path.insert(0, str(V13.parents[1]))
import src.config as SC  # noqa: E402

SC.OUTPUT_DIR = Path(args.outdir)
sys.path.insert(0, str(V13))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

import v13cfg as C  # noqa: E402
import features as FT  # noqa: E402
import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
import v13cand as V  # noqa: E402
from gnoesj_features import log  # noqa: E402
from l3ae import L3AE, semantic_matrix  # noqa: E402
from qwen_emb import load_qwen_embeddings  # noqa: E402

from src.config import K, N_ITEMS, N_USERS  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

OUT = Path(args.outdir)
G14 = OUT / "V14gate"
FOLDS14, EMB14 = G14 / "folds", G14 / "emb"
GATE_FOLDS, EVAL_FOLD = [42, 1, 2], 42
ARMS = ("v12", "v13", "v14")
N_ALP = 50
NEWBIT_ALP = np.uint32(1 << (len(FT.SOURCES) + 2))
DROP = {"v12": ("s_frr", "frr_rank", "s_alp", "alp_rank"), "v13": ("s_alp", "alp_rank"), "v14": ()}
SEEDS = (42, 43)
ALP = dict(epochs=35, dim=128, hidden=1024, tau=0.15, layers=2, nneg=1024, lr=5e-4, batch=4096)


def arm_mask(src, arm):
    src = np.asarray(src).astype(np.uint32)
    if arm == "v12":
        return (src & ~(V.NEWBIT_FRR | NEWBIT_ALP)) != 0
    if arm == "v13":
        return (src & ~NEWBIT_ALP) != 0
    return np.ones(len(src), bool)


def sub_path(o, h, arm, k=None):
    return FOLDS14 / (f"o{o}_{h}sub_{arm}.pkl" if k is None else f"chunks/o{o}_{h}sub_{arm}_c{k:02d}.pkl")


def eval_chunk(arm, k):
    return FOLDS14 / f"eval/o{EVAL_FOLD}_Beval_{arm}_c{k:02d}.pkl"


def done_mark(o, k):
    return FOLDS14 / f"chunks/o{o}_c{k:02d}.done"


# ───────────── AlphaRec (alpharec_probe.py와 같은 모델, 35 에폭 고정) ─────────────
def ensure_alpharec(o, hist, Zq):
    path = EMB14 / f"alp_o{o}.npz"
    if path.exists():
        return path
    t = time.time()
    torch.manual_seed(0)
    dev = "cuda"
    X = sp.csr_matrix((np.ones(len(hist), np.float32), (hist["user_id"].to_numpy(), hist["item_id"].to_numpy())),
                      shape=(N_USERS, N_ITEMS))
    Z = Zq / np.linalg.norm(Zq, axis=1, keepdims=True)
    du, di = np.asarray(X.sum(1)).ravel(), np.asarray(X.sum(0)).ravel()
    Zu = np.asarray(sp.diags(1 / np.maximum(du, 1)) @ X @ Z, dtype=np.float32)
    Zu /= np.maximum(np.linalg.norm(Zu, axis=1, keepdims=True), 1e-8)
    Zi_t, Zu_t = torch.from_numpy(Z).to(dev), torch.from_numpy(Zu).to(dev)
    del Zu
    Rn = (sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ X @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))).tocoo()

    def to_t(m):
        m = m.tocoo()
        return torch.sparse_coo_tensor(np.vstack([m.row, m.col]), m.data.astype(np.float32), m.shape).coalesce().to(dev)

    R_t, RT_t = to_t(Rn), to_t(Rn.T)
    mlp = nn.Sequential(nn.Linear(Z.shape[1], ALP["hidden"]), nn.LeakyReLU(), nn.Linear(ALP["hidden"], ALP["dim"])).to(dev)

    def forward():
        eu, ei = mlp(Zu_t), mlp(Zi_t)
        ou, oi = [eu], [ei]
        for _ in range(ALP["layers"]):
            eu, ei = torch.sparse.mm(R_t, ei), torch.sparse.mm(RT_t, eu)
            ou.append(eu)
            oi.append(ei)
        return torch.stack(ou).mean(0), torch.stack(oi).mean(0)

    opt = torch.optim.Adam(mlp.parameters(), lr=ALP["lr"])
    pu = torch.from_numpy(hist["user_id"].to_numpy().astype(np.int64)).to(dev)
    pi = torch.from_numpy(hist["item_id"].to_numpy().astype(np.int64)).to(dev)
    for ep in range(1, ALP["epochs"] + 1):
        perm = torch.randperm(len(pu), device=dev)
        tot = 0.0
        for s in range(0, len(perm), ALP["batch"]):
            b = perm[s:s + ALP["batch"]]
            eu, ei = forward()
            u = TF.normalize(eu[pu[b]], dim=1)
            p = TF.normalize(ei[pi[b]], dim=1)
            n = TF.normalize(ei[torch.randint(0, N_ITEMS, (ALP["nneg"],), device=dev)], dim=1)
            pos = (u * p).sum(1, keepdim=True) / ALP["tau"]
            neg = (u @ n.T) / ALP["tau"]
            loss = -(pos.squeeze(1) - torch.logsumexp(torch.cat([pos, neg], 1), 1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep % 5 == 0:
            log(f"  o{o} AlphaRec epoch {ep}: loss {tot / len(perm):.4f}")
    with torch.no_grad():
        eu, ei = forward()
        np.savez(path, U=TF.normalize(eu, dim=1).cpu().numpy(), I=TF.normalize(ei, dim=1).cpu().numpy())
    del mlp, opt, R_t, RT_t, Zi_t, Zu_t, pu, pi
    torch.cuda.empty_cache()
    log(f"o{o}: AlphaRec {ALP['epochs']} 에폭 ({time.time() - t:.0f}s)")
    return path


class BuilderV14(V.BuilderV13):
    def __init__(self, df, M, B_l3, frr_U, frr_I, alp_U, alp_I, vae_epochs=200):
        super().__init__(df, M, B_l3, frr_U, frr_I, vae_epochs=vae_epochs)
        self.aU, self.aI = alp_U, alp_I

    def _scores(self, ub, Xb):
        S = super()._scores(ub, Xb)
        S["s_alp"] = (self.aU[torch.from_numpy(np.asarray(ub, np.int64)).cuda()] @ self.aI.T).cpu().numpy()
        return S

    def _select(self, S, seen_r, seen_c):
        src = super()._select(S, seen_r, seen_c)
        sr = torch.from_numpy(np.asarray(seen_r, np.int64)).cuda()
        sc = torch.from_numpy(np.asarray(seen_c, np.int64)).cuda()
        A = torch.from_numpy(np.ascontiguousarray(S["s_alp"], dtype=np.float32)).cuda()
        A[sr, sc] = -torch.inf
        top = torch.topk(A, N_ALP, dim=1).indices.cpu().numpy()
        del A
        src[np.repeat(np.arange(len(top)), N_ALP), top.ravel()] |= NEWBIT_ALP
        src[seen_r, seen_c] = 0
        return src


# ───────────── 1) fold 만들기 (묶음 단위, 이어서 하기) ─────────────
def build():
    for d in (FOLDS14 / "chunks", FOLDS14 / "eval", EMB14, C.EMB):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train = load_train()
    tu, A, B = C.users_AB()
    isA = np.zeros(tu.max() + 1, bool)
    isA[A] = True
    users = np.sort(np.concatenate([A, B]))
    chunks = np.array_split(users, math.ceil(len(users) / args.chunk))
    M = S_q = Zq = None
    for o in GATE_FOLDS:
        merged = [sub_path(o, h, a) for h in "AB" for a in ARMS]
        if all(q.exists() for q in merged):
            log(f"o{o}: 이미 있음")
            continue
        todo = [k for k in range(len(chunks)) if not done_mark(o, k).exists()]
        if todo:
            t = time.time()
            if M is None:
                M = FT.load_M()
                Zq = np.asarray(load_qwen_embeddings("4B"), np.float32)
                S_q = semantic_matrix(C.LF_L3, E=Zq)
            hist, va = split_per_user(train, seed=o)
            fr = C.emb_path("fr", f"o{o}")
            if not fr.exists():
                shutil.copyfile(OUT / "V10_freedom" / f"emb_o{o}.npz", fr)  # V12가 쓴 FREEDOM 임베딩
            p_fr, p_frr = V.ensure_freedom(f"o{o}", hist)
            p_alp = ensure_alpharec(o, hist, Zq)
            l3 = L3AE(hist, S=S_q)
            fU, fI = V.load_emb(p_frr)
            aU, aI = V.load_emb(p_alp)
            b = BuilderV14(hist, M, l3.B, fU, fI, aU, aI, vae_epochs=C.VAE_EPOCHS)
            log(f"o{o}: 준비 완료 ({time.time() - t:.0f}s), 남은 묶음 {len(todo)}/{len(chunks)}, RAM {ram_pct():.1f}% (최고 {PEAK[0]:.1f}%)")
            fn_frr, fn_alp, fn_fr = V.emb_fn(p_frr, b.X), V.emb_fn(p_alp, b.X), V.emb_fn(p_fr, b.X)
            for n_done, k in enumerate(todo):
                tc = time.time()
                ub = chunks[k]
                F = FT.label(b.build(ub), va)
                u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
                F["l3q_rank"] = V.score_rank(l3.scores, u, i)[1]
                F["frr_rank"] = V.score_rank(fn_frr, u, i)[1]
                F["alp_rank"] = V.score_rank(fn_alp, u, i)[1]
                F["fr_s"], F["fr_rank"] = V.score_rank(fn_fr, u, i)
                torch.cuda.empty_cache()
                src = F["src"].to_numpy().astype(np.uint32)
                y = F["y"].to_numpy() == 1
                frr_only = arm_mask(src, "v13") & ~arm_mask(src, "v12")
                alp_only = ~arm_mask(src, "v13")
                for h in "AB":
                    hm = isA[u] if h == "A" else ~isA[u]
                    for arm in ARMS:
                        H = F[hm & arm_mask(src, arm)].reset_index(drop=True)
                        H = FT.add_rank_features(H, R.RANKED)
                        if o == EVAL_FOLD and h == "B":
                            pd.to_pickle(H, eval_chunk(arm, k))
                        pd.to_pickle(V.sampled(H, o), sub_path(o, h, arm, k))
                        del H
                        gc.collect()
                done_mark(o, k).touch()
                el = time.time() - tc
                left = (len(todo) - n_done - 1) * el
                log(f"o{o} 묶음 {k + 1}/{len(chunks)}: {len(ub):,}명, 유저당 {len(F) / len(ub):.0f}개 "
                    f"(FREEDOM-R만 {frr_only.sum() / len(ub):.1f}, AlphaRec만 {alp_only.sum() / len(ub):.1f}; "
                    f"정답 {int(y.sum()):,}, FREEDOM-R만 {int((frr_only & y).sum())}, AlphaRec만 {int((alp_only & y).sum())}) "
                    f"— {el:.0f}s, 이 fold 남은 시간 약 {left / 60:.0f}분, RAM {ram_pct():.1f}% (최고 {PEAK[0]:.1f}%)")
                del F, src, y, frr_only, alp_only
                gc.collect()
            del b, l3, fU, fI, aU, aI, fn_frr, fn_alp, fn_fr, hist, va
            gc.collect()
            torch.cuda.empty_cache()
        for h in "AB":
            for arm in ARMS:
                out = sub_path(o, h, arm)
                if out.exists():
                    continue
                parts = [sub_path(o, h, arm, k) for k in range(len(chunks))]
                tmp = out.with_suffix(".tmp")
                pd.to_pickle(pd.concat([pd.read_pickle(q) for q in parts], ignore_index=True), tmp)
                tmp.replace(out)
                for q in parts:
                    q.unlink()
                gc.collect()
        log(f"o{o}: 표본 파일 합침 | 누적 {(time.time() - t0) / 60:.0f}분, RAM 최고 {PEAK[0]:.1f}%")
    log(f"fold 만들기 끝 ({(time.time() - t0) / 60:.0f}분)")


# ───────────── 2) 확인 실험 ─────────────
def gate():
    import xgboost as xgb

    t0 = time.time()
    _, va = split_per_user(load_train(), seed=EVAL_FOLD)
    gt = gt_from_df(va)
    _, _, B = C.users_AB()
    usB = np.array([x for x in B if x in gt])
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    ngt = sum(len(gt[x]) for x in usB)
    allf = R.feats_of(pd.read_pickle(sub_path(EVAL_FOLD, "A", "v14")).iloc[:5], "raw")
    v12f = set(xgb.Booster(model_file=str(OUT / "V12_local" / "xgb_s42.json")).feature_names)
    n_chunks = len(list((FOLDS14 / "eval").glob("*_v14_c*.pkl")))
    H = {}
    for arm in ARMS:
        feats = [c for c in allf if c not in DROP[arm]]
        if arm == "v12":
            assert set(feats) == v12f, f"v12 특징이 V12와 다름: {set(feats) ^ v12f}"
        mdir = G14 / "gate" / arm
        mdir.mkdir(parents=True, exist_ok=True)
        MF.train_xgb(mdir, [sub_path(o, "A", arm) for o in GATE_FOLDS], feats, SEEDS, sub_path(EVAL_FOLD, "B", arm))
        ms = []
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(mdir / f"xgb_s{s}.json")
            ms.append((m, int((mdir / f"xgb_s{s}.trees").read_text())))
        us, its, ps, cover = [], [], [], 0
        files = sorted((FOLDS14 / "eval").glob(f"o{EVAL_FOLD}_Beval_{arm}_c*.pkl"))
        assert len(files) == n_chunks, (arm, len(files), n_chunks)
        for q in files:
            E = pd.read_pickle(q)
            d = xgb.DMatrix(E[feats].to_numpy(np.float32), feature_names=list(feats))
            ps.append(sum(MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE) for m, nt in ms))
            us.append(E["user_id"].to_numpy())
            its.append(E["item_id"].to_numpy())
            cover += int(E["y"].sum())
            del E, d
            gc.collect()
        rec = R.top_k(np.concatenate(us), np.concatenate(its), np.concatenate(ps))
        H[arm] = np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float)
        log(f"  {arm}: 특징 {len(feats)}개, 후보 안 정답 {cover:,}/{ngt:,} ({cover / ngt:.1%}), Recall@20 {H[arm].sum() / den.sum():.5f}")
    R.paired("v13 − v12 (FREEDOM-R 후보·특징)", H["v13"], H["v12"], den)
    R.paired("v14 − v12 (FREEDOM-R + AlphaRec 후보·특징)", H["v14"], H["v12"], den)
    R.paired("v14 − v13 (AlphaRec을 더한 몫)", H["v14"], H["v13"], den)
    rel = {a: H[a].sum() / H["v12"].sum() - 1 for a in ("v13", "v14")}
    ok = [a for a in ("v13", "v14") if rel[a] >= C.GATE_MIN]
    best = max(ok, key=lambda a: rel[a]) if ok else None
    dec = {"recall": {a: H[a].sum() / den.sum() for a in ARMS}, "rel_gain_vs_v12": rel, "threshold": C.GATE_MIN,
           "go": best is not None, "best_arm": best}
    (G14 / "gate14.json").write_text(json.dumps(dec, indent=1))
    log(f"판정: {dec} ({(time.time() - t0) / 60:.0f}분, RAM 최고 {PEAK[0]:.1f}%)")


if __name__ == "__main__":
    log(f"시작 (단계 {args.stage}, 묶음 {args.chunk}명, RAM 한도 {args.limit}%), RAM {ram_pct():.1f}%")
    if args.stage in ("all", "build"):
        build()
    if args.stage in ("all", "gate"):
        gate()
