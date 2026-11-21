"""[V12] 후보 출처 추가 — L3AE-Qwen4B 점수 상위 100 (analysis/l3cand_gate.py에서 검증한 것과 같은 코드) — 담당: kwonyeonghun (권영훈)

V10 후보 생성기(features.FeatureBuilderV3, 출처 17개)에 출처 하나를 더한다:
  l3q_100 = L3AE(구매 EASE + Qwen3-Embedding-4B 텍스트 의미 정규화, λ=500, λF=3, γ=300) 점수 상위 100.
  새로 들어오는 상품은 유저당 약 19개, 그 정밀도는 기존 후보의 1.43배 (fold 42 B 사전 측정).
  확인 실험(fold 3개 XGBoost): 같은 특징에서 후보만 추가 → Recall@20 0.07945 → 0.08040 (+1.20%, P=0.054).
특징: V10 100개 + s_l3q (L3AE 점수, 모든 후보 행) + l3q_rank (그 유저가 안 본 전체 상품 중 순위). FREEDOM 특징은 V10 fold 임베딩으로 다시 계산.
"""
import numpy as np
import torch

import features as FT
import multifold as MF
import ranker as R

from src.config import N_ITEMS, N_USERS

N_NEW = 100
LF_QWEN = 3.0  # analysis/emb_check.py에서 fold 42 A 유저로 고른 값
NEWBIT = np.uint32(1 << len(FT.SOURCES))
OLD_BIT = FT.BIT["rp3_150"] | FT.BIT["ease_150"] | FT.BIT["ord_30"]  # V9~V10 'old' 표시와 같은 정의
CH = 2048


class BuilderL3(FT.FeatureBuilderV3):
    """V3 생성기 + 출처 하나: L3AE-Qwen 점수(s_l3q) 상위 N_NEW. s_l3q는 모든 후보 행의 특징으로도 남음."""

    def __init__(self, df, M, B_l3):
        super().__init__(df, M)
        self.B_l3 = B_l3

    def _scores(self, ub, Xb):
        S = super()._scores(ub, Xb)
        xs = torch.from_numpy(Xb.toarray()).cuda()
        S["s_l3q"] = (xs @ self.B_l3).cpu().numpy()
        del xs
        return S

    def _select(self, S, seen_r, seen_c):
        src = super()._select(S, seen_r, seen_c)
        A = torch.from_numpy(np.ascontiguousarray(S["s_l3q"], dtype=np.float32)).cuda()
        A[torch.from_numpy(np.asarray(seen_r, np.int64)).cuda(), torch.from_numpy(np.asarray(seen_c, np.int64)).cuda()] = -torch.inf
        top = torch.topk(A, N_NEW, dim=1).indices.cpu().numpy()
        del A
        src[np.repeat(np.arange(len(top)), N_NEW), top.ravel()] |= NEWBIT
        src[seen_r, seen_c] = 0
        return src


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


def freedom_fn(npz, X):
    """V10 FREEDOM fold 임베딩(float16 저장)으로 점수 함수. 본 상품은 그 fold의 보이는 이력 X로 가림."""
    z = np.load(npz)
    U = torch.from_numpy(z["U"].astype(np.float32)).cuda()
    I = torch.from_numpy(z["I"].astype(np.float32)).cuda()

    def fn(ub):
        S = U[torch.from_numpy(ub.astype(np.int64)).cuda()] @ I.T
        S[torch.from_numpy(X[ub].toarray()).cuda() > 0] = -torch.inf
        return S
    return fn


def keep_hash(o, u, i, rate=MF.NEG_RATE):
    """오답 표본 여부를 (fold, 유저, 상품) 해시로 정함 → 같은 행은 어느 실행에서도 같은 결과."""
    key = ((np.uint64(o) * np.uint64(N_USERS) + u.astype(np.uint64)) * np.uint64(N_ITEMS) + i.astype(np.uint64))
    h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h % np.uint64(1 << 24)).astype(np.float64) / (1 << 24) < rate


def sampled(G, o):
    """정답이 후보에 있는 유저만 + 정답 전부 + 오답 20% (V9~V10 표본 파일과 같은 규칙, 표본 방식만 해시)."""
    G = R.with_pos(G)
    y = G["y"].to_numpy() == 1
    return G[y | keep_hash(o, G["user_id"].to_numpy(), G["item_id"].to_numpy())].reset_index(drop=True)
