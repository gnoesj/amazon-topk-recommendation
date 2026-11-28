"""[V13] 후보 생성기와 보조 함수 — 담당: kwonyeonghun (권영훈)

V10 후보 생성기(features.FeatureBuilderV3, 출처 17개)에 출처 두 개를 더한다:
  l3q_100 (V12): L3AE(구매 EASE + Qwen3-Embedding-4B 텍스트 의미 정규화) 점수 상위 100
  frr_50  (V13): FREEDOM-R(리뷰 텍스트 그래프를 더한 FREEDOM) 점수 상위 50
갈래: v12 = FREEDOM-R 출처로만 들어온 행을 뺀 후보 (= V12 후보), v13 = 전부.
특징: s_l3q·s_frr(모든 후보 행의 점수) + l3q_rank·frr_rank·fr_rank(그 유저가 안 본 전체 상품 중 순위) + fr_s.
"""
import numpy as np
import torch

import features as FT
import gpu_ops as gpu
import multifold_training as MF
import ranker as R
import pipeline_config as C
from freedom_model import FreedomModel, item_graph
from base_features import load_meta_arrays, log
from review_graph import review_embeddings, review_graph

from src.config import N_ITEMS, N_USERS

NEWBIT_L3 = np.uint32(1 << len(FT.SOURCES))
NEWBIT_FRR = np.uint32(1 << (len(FT.SOURCES) + 1))
OLD_BIT = FT.BIT["rp3_150"] | FT.BIT["ease_150"] | FT.BIT["ord_30"]  # V9~V12의 'old' 표시와 같은 정의
CH = 2048


class BuilderV13(FT.FeatureBuilderV3):
    def __init__(self, df, M, B_l3, frr_U, frr_I, vae_epochs=200):
        super().__init__(df, M, vae_epochs=vae_epochs)
        self.B_l3, self.fU, self.fI = B_l3, frr_U, frr_I

    def _scores(self, ub, Xb):
        S = super()._scores(ub, Xb)
        xs = torch.from_numpy(Xb.toarray()).cuda()
        S["s_l3q"] = (xs @ self.B_l3).cpu().numpy()
        S["s_frr"] = (self.fU[torch.from_numpy(np.asarray(ub, np.int64)).cuda()] @ self.fI.T).cpu().numpy()
        del xs
        return S

    def _select(self, S, seen_r, seen_c):
        src = super()._select(S, seen_r, seen_c)
        sr = torch.from_numpy(np.asarray(seen_r, np.int64)).cuda()
        sc = torch.from_numpy(np.asarray(seen_c, np.int64)).cuda()
        for key, n, bit in (("s_l3q", C.N_L3, NEWBIT_L3), ("s_frr", C.N_FRR, NEWBIT_FRR)):
            A = torch.from_numpy(np.ascontiguousarray(S[key], dtype=np.float32)).cuda()
            A[sr, sc] = -torch.inf
            top = torch.topk(A, n, dim=1).indices.cpu().numpy()
            del A
            src[np.repeat(np.arange(len(top)), n), top.ravel()] |= bit
        src[seen_r, seen_c] = 0
        return src


def arm_mask(src, arm):
    src = np.asarray(src).astype(np.uint32)
    return (src & ~NEWBIT_FRR) != 0 if arm == "v12" else np.ones(len(src), bool)


@torch.no_grad()
def score_rank(score_fn, u, i):
    """score_fn(유저 배열) → (유저 x 전체 상품) 점수 (본 상품 −inf). 행 (u, i)의 점수와 전체 순위."""
    u, i = np.asarray(u), np.asarray(i)
    s_out, r_out = np.empty(len(u), np.float32), np.empty(len(u), np.float32)
    order = np.argsort(u, kind="stable")
    us, start = np.unique(u[order], return_index=True)
    end = np.r_[start[1:], len(u)]
    for c in range(0, len(us), CH):
        ub = us[c:c + CH]
        S = score_fn(ub)
        idx = torch.argsort(S, dim=1, descending=True)
        rank = torch.empty_like(idx, dtype=torch.int32)
        rank.scatter_(1, idx, torch.arange(1, S.shape[1] + 1, device="cuda", dtype=torch.int32).expand_as(idx))
        del idx
        rows = order[start[c]:end[min(c + CH, len(us)) - 1]]
        li = torch.from_numpy(np.searchsorted(ub, u[rows])).cuda()
        ii = torch.from_numpy(i[rows].astype(np.int64)).cuda()
        s_out[rows] = S[li, ii].cpu().numpy()
        r_out[rows] = rank[li, ii].float().cpu().numpy()
        del S, rank
    return s_out, r_out


def load_emb(npz):
    z = np.load(npz)
    return torch.from_numpy(z["U"].astype(np.float32)).cuda(), torch.from_numpy(z["I"].astype(np.float32)).cuda()


def emb_fn(npz, X):
    U, I = load_emb(npz)

    def fn(ub):
        S = U[torch.from_numpy(ub.astype(np.int64)).cuda()] @ I.T
        S[torch.from_numpy(X[ub].toarray()).cuda() > 0] = -torch.inf
        return S
    return fn


def ensure_freedom(name, hist):
    """fold(name)의 FREEDOM·FREEDOM-R 임베딩이 없으면 그 fold의 보이는 이력(hist)으로 학습해 저장."""
    p_fr, p_frr = C.emb_path("fr", name), C.emb_path("frr", name)
    if p_fr.exists() and p_frr.exists():
        return p_fr, p_frr
    import time

    t = time.time()
    E_st = gpu.load_st_embeddings()
    Gm = item_graph(load_meta_arrays(), E_st)
    if not p_fr.exists():
        fm = FreedomModel(hist, E_st, Gm)
        fm.train_epochs(C.FR_EPOCHS)
        fm.save(p_fr)
        del fm
    if not p_frr.exists():
        G = ((1 - C.C_REV) * Gm + C.C_REV * review_graph(hist, review_embeddings())).coalesce()
        fm = FreedomModel(hist, E_st, G)
        fm.train_epochs(C.FRR_EPOCHS)
        fm.save(p_frr)
        del fm, G
    torch.cuda.empty_cache()
    log(f"{name}: FREEDOM {C.FR_EPOCHS} 에폭 + FREEDOM-R {C.FRR_EPOCHS} 에폭 ({time.time() - t:.0f}s)")
    return p_fr, p_frr


def keep_hash(o, u, i, rate=MF.NEG_RATE):
    """오답 표본 여부를 (fold, 유저, 상품) 해시로 정함 → 두 갈래에서 같은 행은 같은 결과."""
    key = ((np.uint64(o) * np.uint64(N_USERS) + u.astype(np.uint64)) * np.uint64(N_ITEMS) + i.astype(np.uint64))
    h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h % np.uint64(1 << 24)).astype(np.float64) / (1 << 24) < rate


def sampled(G, o):
    """정답이 후보에 있는 유저만 + 정답 전부 + 오답 20% (V9~V12 표본 파일과 같은 규칙)."""
    G = R.with_pos(G)
    y = G["y"].to_numpy() == 1
    return G[y | keep_hash(o, G["user_id"].to_numpy(), G["item_id"].to_numpy())].reset_index(drop=True)
