"""[V12] L3AE — 텍스트 의미 정규화를 넣은 EASE (Moon, Park, Lee, CIKM 2025) — 담당: kwonyeonghun (권영훈)

EASE(Steck, WWW 2019)는 재현성 연구들에서 가장 강한 기준선이지만 구매 기록만 씀 → 구매가 적은 비인기 상품에 약함.
L3AE는 두 단계 닫힌 해:
  ① 상품 텍스트 임베딩 F(범용 bge-small, 정규화)에 EASE: S = EASE(FFᵀ, λF) → 텍스트로 본 상품-상품 가중치
  ② min_B ||X − XB||² + λ||B||² + γ||B − S||²,  diag(B) = 0
     → P = (XᵀX + (λ+γ)I)⁻¹,  M = P(XᵀX + γS),  B = M − P·diag(M_jj / P_jj)
  구매가 많은 상품 쌍은 구매 기록이, 구매가 적은 상품은 텍스트 행렬 S가 가중치를 정함 (γ가 그 균형).
점수 = X[u] @ B. 특징은 FREEDOM과 같은 형태: l3_s (점수), l3_rank (그 유저가 안 본 전체 상품 중 순위).
하이퍼파라미터는 analysis/sideease_check.py에서 fold 42 A 유저로 고름:
  B 유저 단일 비교 Recall@20 0.05365 (EASE 0.04555, FREEDOM 0.04650), 비인기 @100 0.0545 (EASE 0.0272, FREEDOM 0.0419).
"""
import numpy as np
import scipy.sparse as sp
import torch

import gpu_ops as gpu

from src.config import N_ITEMS, N_USERS

DEV = "cuda"
CH = 2048
P_L3 = dict(lam=500.0, lam_f=0.3, gam=300.0)


def _inv_spd(A):
    L = torch.linalg.cholesky(A)
    P = torch.cholesky_inverse(L)
    del L
    return P


def semantic_matrix(lam_f=P_L3["lam_f"], E=None):
    """S = EASE(FFᵀ, λF): fold와 무관 (상품 텍스트만 씀) → 한 번 만들어 여러 fold에서 재사용.
    E: 상품 임베딩 (없으면 bge-small). [V12] Qwen3-Embedding-4B는 qwen_embedding.load_qwen_embeddings("4B"), λF = 3."""
    E = torch.from_numpy(np.asarray(gpu.load_st_embeddings() if E is None else E, np.float32)).to(DEV)
    E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-9)
    A = E @ E.T
    del E
    A.diagonal().add_(lam_f)
    P = _inv_spd(A)
    del A
    S = P / (-P.diagonal())[None, :]
    del P
    S.fill_diagonal_(0)
    return S


class L3AE:
    def __init__(self, df, S=None, **kw):
        p = {**P_L3, **kw}
        self.X = sp.csr_matrix((np.ones(len(df), np.float32), (df["user_id"].to_numpy(), df["item_id"].to_numpy())),
                               shape=(N_USERS, N_ITEMS))
        S = semantic_matrix(p["lam_f"]) if S is None else S
        G = torch.from_numpy((self.X.T @ self.X).toarray()).to(DEV)
        A = G.clone()
        A.diagonal().add_(p["lam"] + p["gam"])
        P = _inv_spd(A)
        del A
        G.add_(p["gam"] * S)
        M = P @ G
        del G
        self.B = M - P * (M.diagonal() / P.diagonal())[None, :]
        del M, P
        self.B.fill_diagonal_(0)
        torch.cuda.empty_cache()

    @torch.no_grad()
    def scores(self, users):
        xs = torch.from_numpy(self.X[np.asarray(users)].toarray()).to(DEV)
        S = xs @ self.B
        S[xs > 0] = -torch.inf
        return S

    @torch.no_grad()
    def features(self, u, i):
        """후보 행 (u, i) → (l3_s, l3_rank). 행 순서는 입력과 같음 (freedom_model.py와 같은 방식)."""
        u, i = np.asarray(u), np.asarray(i)
        s_out, r_out = np.empty(len(u), np.float32), np.empty(len(u), np.float32)
        order = np.argsort(u, kind="stable")
        us, start = np.unique(u[order], return_index=True)
        end = np.r_[start[1:], len(u)]
        for c in range(0, len(us), CH):
            ub = us[c:c + CH]
            S = self.scores(ub)
            idx = torch.argsort(S, dim=1, descending=True)
            rank = torch.empty_like(idx, dtype=torch.int32)
            rank.scatter_(1, idx, torch.arange(1, S.shape[1] + 1, device=DEV, dtype=torch.int32).expand_as(idx))
            del idx
            rows = order[start[c]:end[min(c + CH, len(us)) - 1]]
            li = torch.from_numpy(np.searchsorted(ub, u[rows])).to(DEV)
            ii = torch.from_numpy(i[rows].astype(np.int64)).to(DEV)
            s_out[rows] = S[li, ii].cpu().numpy()
            r_out[rows] = rank[li, ii].float().cpu().numpy()
            del S, rank
        return s_out, r_out
