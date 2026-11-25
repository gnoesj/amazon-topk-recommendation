"""[V10] 새 그래프 필터 GFF — 학습 없는 스펙트럼 필터 (GF-CF·Turbo-CF·BSPM·ChebyCF 계열) — 담당: kwonyeonghun (권영훈)

analysis/spectral_probe.py에서 A 유저로 고른 설정 (B 유저 단일 모델 Recall@20: GF-CF +10.0%, EASE +9.0%):
    R̃ = D_u^{-a} X D_i^{-b},   P̃ = R̃ᵀR̃ = V Λ Vᵀ   (Λ는 최댓값이 1이 되게 나눔)
    s_u = (R̃_u P̃ / λ_max) ⊙ d_i^γ  +  α · (X_u D_i^{-b}) V_k V_kᵀ ⊙ d_i^b
    a = 0.3 (유저 정규화를 GF-CF의 0.5보다 약하게), b = 0.5, α = 0.1, k = 128, γ = 0.3 (차수 보정: 인기 상품을 조금 더)
특징: s_gff (점수), r_gff (그 유저가 안 본 전체 상품 중 순위, 1 = 최고). 후보 집합과 무관하게 계산되므로 표본 파일에도 그대로 붙일 수 있다.
"""
import numpy as np
import scipy.sparse as sp
import torch

from src.config import N_ITEMS, N_USERS

GFF = dict(a=0.3, b=0.5, alpha=0.1, k=128, gamma=0.3)
CH = 4096


class GFFModel:
    def __init__(self, df, dev="cuda", **kw):
        p = {**GFF, **kw}
        self.dev, self.alpha, self.k = dev, p["alpha"], p["k"]
        X = sp.csr_matrix((np.ones(len(df), np.float32), (df["user_id"].to_numpy(), df["item_id"].to_numpy())),
                          shape=(N_USERS, N_ITEMS))
        X.data[:] = 1
        du = np.asarray(X.sum(1)).ravel() + 1e-9
        di = np.asarray(X.sum(0)).ravel() + 1e-9
        self.X = X
        self.Rn = (sp.diags(du ** -p["a"]) @ X @ sp.diags(di ** -p["b"])).tocsr().astype(np.float32)
        self.Xd = (X @ sp.diags(di ** -p["b"])).tocsr().astype(np.float32)
        P = torch.from_numpy((self.Rn.T @ self.Rn).toarray()).to(dev)
        lam, V = torch.linalg.eigh(P)
        self.P = P / lam[-1]
        self.Vk = V[:, -self.k:].flip(1).contiguous()
        del V, lam
        torch.cuda.empty_cache()
        self.dg = torch.from_numpy(di ** p["gamma"]).float().to(dev)
        self.dib = torch.from_numpy(di ** p["b"]).float().to(dev)

    def _dense(self, M, rows):
        return torch.from_numpy(M[rows].toarray()).to(self.dev)

    def scores(self, users):
        S = (self._dense(self.Rn, users) @ self.P) * self.dg
        S += self.alpha * ((self._dense(self.Xd, users) @ self.Vk) @ self.Vk.T) * self.dib
        S[self._dense(self.X, users) > 0] = -torch.inf  # 이미 본 상품 제외
        return S

    def features(self, u, i):
        """후보 행 (u, i) → (s_gff, r_gff). 행 순서는 입력과 같음."""
        u, i = np.asarray(u), np.asarray(i)
        s_out = np.empty(len(u), np.float32)
        r_out = np.empty(len(u), np.float32)
        order = np.argsort(u, kind="stable")
        us, start = np.unique(u[order], return_index=True)
        end = np.r_[start[1:], len(u)]
        for c in range(0, len(us), CH):
            ub = us[c:c + CH]
            S = self.scores(ub)
            rank = torch.empty_like(S, dtype=torch.int32)
            idx = torch.argsort(S, dim=1, descending=True)
            rank.scatter_(1, idx, torch.arange(1, S.shape[1] + 1, device=self.dev, dtype=torch.int32).expand_as(idx))
            del idx
            rows = order[start[c]:end[min(c + CH, len(us)) - 1]]
            loc = np.searchsorted(ub, u[rows])
            li = torch.from_numpy(loc).to(self.dev)
            ii = torch.from_numpy(i[rows].astype(np.int64)).to(self.dev)
            s_out[rows] = S[li, ii].cpu().numpy()
            r_out[rows] = rank[li, ii].float().cpu().numpy()
            del S, rank
        return s_out, r_out
