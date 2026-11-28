"""[V11] FREEDOM-U — FREEDOM + 파일 순서 이웃 유저 그래프 — 담당: kwonyeonghun (권영훈)

[V11] 유저-유저 고정 그래프(user_graph): train_reviews.jsonl 블록 순서상 ±w 안의 이웃 유저를 1/거리 가중으로 잇고
  (shared=True면 그 fold의 보이는 이력에서 상품을 하나 이상 같이 산 이웃만), 유저 ID 임베딩을 이 그래프로 한 번 전파해 유저 표현에 더한다.
  상품 쪽 고정 그래프(FREEDOM)와 대칭인 구조. 근거: DRAGON(Zhou 외 2023)의 유저-유저 동질 그래프. 순서 정보를 단독 규칙이 아니라
  협업·콘텐츠 신호와 함께 학습되는 그래프 간선으로 쓴다 (교수님 공지: 이번 대회에 한해 허용, 보고서 기술).

[V11] 학습 목적 옵션 loss="ssm": BPR(정답 1개 vs 오답 1개) 대신 sampled softmax(정답 1개 vs 오답 n_neg개를 동시에 경쟁, cosine 점수/온도 τ).
  근거: LightGCN 계열은 BPR로 학습하면 성능이 크게 덜 나온다는 결과 — Wu 외 "On the Effectiveness of Sampled Softmax Loss for Item
  Recommendation"(ACM TOIS), SimpleX(CIKM 2021, cosine 대조 손실). 그래프·특징 구조는 V10과 같고 학습 목적만 바꿈.

근거: Zhou & Shen, "A Tale of Two Graphs: Freezing and Denoising Graph Structures for Multimodal Recommendation" (ACM MM 2023)
  (1) 상품-상품 그래프: 상품 정보(모달리티)의 cosine 유사도로 이웃 k개 그래프를 한 번 만들고 학습 중에 바꾸지 않음(freeze).
      LATTICE(그래프를 학습)보다 좋고 가볍다는 것이 논문의 주장. 상품 ID 임베딩을 이 그래프로 한 번 전파해 상품 표현에 더함.
  (2) 유저-상품 그래프: 차수 기반 간선 제거(degree-sensitive pruning) — 매 에폭 간선의 ρ만 남기되, 양 끝 차수가 큰 간선일수록
      더 잘 빠지게(가중치 1/√(d_u·d_i)) 표본 → LightGCN 전파.
  (3) 손실: BPR(유저, 최종 상품 표현) + λ_m · BPR(유저, 텍스트 투영) (모달리티 정렬).
우리 데이터에 맞춘 점:
  - 모달리티 = 텍스트(상품명|카테고리|브랜드|특징 문구의 bge-small 문장 임베딩, 팀 공용 캐시) + 속성(세부 카테고리·브랜드·2단계 카테고리·
    부서가 몇 개 일치하는지 + 0.1·텍스트 cosine). 이미지는 VX_FashionCLIP 실험에서 텍스트 이상의 정보가 없어 쓰지 않음. 두 그래프는 평균.
    (속성 그래프 방식: 일치 수가 IDF cosine보다 A 유저 Recall@50 +3.4%, 시드 2개 모두 우위 → analysis/freedom_attr.py)
  - 학습 60 에폭: fold 42 A 유저의 숨긴 정답으로 10 에폭마다 Recall@50을 재서 고름 (analysis/freedom_check.py)
  - 랭커 특징: fr_s(점수), fr_rank(그 유저가 안 본 전체 상품 중 순위, 1 = 최고). 후보 집합과 무관 → 표본 파일에도 붙일 수 있음.
각 fold는 그 fold의 보이는 이력(학습 이력)으로만 학습한다 (다른 협업 점수와 같은 원칙).
"""
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from src.config import N_ITEMS, N_USERS

P = dict(dim=64, knn=10, ui_layers=2, keep=0.9, lr=1e-3, reg=1e-4, batch=4096, mm_w=0.1,
         loss="bpr", tau=0.1, n_neg=1024)  # [V11] loss="ssm"이면 sampled softmax (오답 n_neg개를 배치 안에서 공유)
DEV = "cuda"
CH = 4096


def _sym_norm(A):
    """sparse torch (n x n) → D^-1/2 A D^-1/2."""
    A = A.coalesce()
    deg = torch.sparse.sum(A, 1).to_dense().clamp(min=1e-12)
    r, c = A.indices()
    v = A.values() * deg[r].rsqrt() * deg[c].rsqrt()
    return torch.sparse_coo_tensor(A.indices(), v, A.shape).coalesce()


def _knn_graph(Sim, k):
    """dense 유사도 (GPU) → 이웃 k개, 대칭화, 정규화한 sparse 그래프."""
    Sim = Sim.clone()
    Sim.fill_diagonal_(-torch.inf)
    idx = torch.topk(Sim, k, dim=1).indices
    n = Sim.shape[0]
    r = torch.arange(n, device=DEV).repeat_interleave(k)
    c = idx.reshape(-1)
    ind = torch.cat([torch.stack([r, c]), torch.stack([c, r])], 1)
    A = torch.sparse_coo_tensor(ind, torch.ones(ind.shape[1], device=DEV), (n, n)).coalesce()
    A = torch.sparse_coo_tensor(A.indices(), torch.ones_like(A.values()), (n, n))  # 중복 간선은 1로
    return _sym_norm(A)


def item_graph(M, E_st, k=P["knn"], attr="count"):
    """고정 상품-상품 그래프 = 0.5·텍스트 kNN + 0.5·속성 kNN (각각 대칭 정규화).
    attr="idf": 속성 원-핫을 희소할수록 크게(IDF) 가중한 cosine / "count": 일치하는 속성 수 + 0.1·텍스트 cosine."""
    T = torch.from_numpy(np.ascontiguousarray(E_st, dtype=np.float32)).to(DEV)
    T = T / T.norm(dim=1, keepdim=True).clamp(min=1e-9)
    St = T @ T.T
    G_text = _knn_graph(St, k)
    cols = []
    for key in ("leaf", "store", "cat2", "dept"):
        code = np.asarray(M[key])
        oh = sp.csr_matrix((np.ones(len(code), np.float32), (np.arange(len(code)), code)))
        idf = np.log(len(code) / (np.asarray(oh.sum(0)).ravel() + 1)).astype(np.float32)
        cols.append(oh @ sp.diags(idf))
    if attr == "count":
        Aa = torch.from_numpy((sp.hstack(cols) > 0).astype(np.float32).toarray()).to(DEV)
        Sa = Aa @ Aa.T + 0.1 * St  # 일치하는 속성 수 (0~4), 동점은 텍스트 유사도로
    else:
        Aa = torch.from_numpy(sp.hstack(cols).toarray()).to(DEV)
        Aa = Aa / Aa.norm(dim=1, keepdim=True).clamp(min=1e-9)
        Sa = Aa @ Aa.T + 0.01 * St  # 속성이 같은 상품끼리의 동점은 텍스트 유사도로 정리
    del Aa, St
    G_attr = _knn_graph(Sa, k)
    del Sa
    torch.cuda.empty_cache()
    return (0.5 * G_text + 0.5 * G_attr).coalesce()


def user_graph(rank, w, X=None, shared=False):
    """[V11] 파일 블록 순서 ±w 이웃 유저 그래프 (1/거리 가중, 대칭 정규화). shared=True면 X(보이는 이력)에서 상품을 같이 산 쌍만."""
    from gnoesj_features import _neighbor_matrix

    Nb = _neighbor_matrix(rank, w, weighted=True).tocoo()
    r, c, v = Nb.row, Nb.col, Nb.data.astype(np.float32)
    if shared:
        Xc = X.tocsr()
        ov = np.asarray(Xc[r].multiply(Xc[c]).sum(1)).ravel()
        r, c, v = r[ov > 0], c[ov > 0], v[ov > 0]
    ind = torch.from_numpy(np.stack([r, c]).astype(np.int64)).to(DEV)
    A = torch.sparse_coo_tensor(ind, torch.from_numpy(v).to(DEV), (N_USERS, N_USERS))
    return _sym_norm(A)


class Freedom(nn.Module):
    def __init__(self, n_u, n_i, n_text):
        super().__init__()
        self.Eu = nn.Embedding(n_u, P["dim"])
        self.Ei = nn.Embedding(n_i, P["dim"])
        nn.init.normal_(self.Eu.weight, std=0.1)
        nn.init.normal_(self.Ei.weight, std=0.1)
        self.proj = nn.Linear(n_text, P["dim"])
        self.u_w = 1.0  # [V11] 유저 그래프 전파 항의 가중치

    def forward(self, Adj, G, Gu=None):
        E = torch.cat([self.Eu.weight, self.Ei.weight])
        out = [E]
        for _ in range(P["ui_layers"]):
            E = torch.sparse.mm(Adj, E)
            out.append(E)
        E = torch.stack(out).mean(0)
        n_u = self.Eu.weight.shape[0]
        U, I = E[:n_u], E[n_u:]
        if Gu is not None:  # [V11] 유저 표현 = LightGCN + 고정 유저 그래프(파일 순서 이웃) 1회 전파
            U = U + self.u_w * torch.sparse.mm(Gu, self.Eu.weight)
        return U, I + torch.sparse.mm(G, self.Ei.weight)  # 상품 표현 = LightGCN + 고정 상품 그래프 1회 전파


class FreedomModel:
    """df = 그 fold의 보이는 이력(user_id, item_id). M = load_meta_arrays(), E_st = 문장 임베딩, G = item_graph(M, E_st) (fold 공통)."""

    def __init__(self, df, E_st, G, seed=0, Gu=None, **kw):
        self.p = {**P, **kw}
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        u = df["user_id"].to_numpy(np.int64)
        i = df["item_id"].to_numpy(np.int64)
        self.u, self.i = torch.from_numpy(u).to(DEV), torch.from_numpy(i).to(DEV)
        self.X = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
        du = np.bincount(u, minlength=N_USERS).astype(np.float32)
        di = np.bincount(i, minlength=N_ITEMS).astype(np.float32)
        self.logw = torch.from_numpy(-0.5 * np.log(du[u] * di[i])).to(DEV)  # 간선 남길 가중치 1/√(d_u d_i)
        self.G = G
        self.Gu = Gu
        self.T = torch.from_numpy(np.ascontiguousarray(E_st, dtype=np.float32)).to(DEV)
        self.m = Freedom(N_USERS, N_ITEMS, self.T.shape[1]).to(DEV)
        self.m.u_w = self.p.get("u_w", 1.0)
        self.opt = torch.optim.Adam(self.m.parameters(), lr=P["lr"])
        self.full = self._adj(torch.ones(len(u), dtype=torch.bool, device=DEV))
        self.ep = 0

    def _adj(self, keep):
        uu, ii = self.u[keep], self.i[keep] + N_USERS
        ind = torch.cat([torch.stack([uu, ii]), torch.stack([ii, uu])], 1)
        n = N_USERS + N_ITEMS
        return _sym_norm(torch.sparse_coo_tensor(ind, torch.ones(ind.shape[1], device=DEV), (n, n)))

    def _pruned(self):
        """차수 기반 간선 제거: Gumbel top-k로 가중치 1/√(d_u d_i)에 비례해 ρ만 비복원 표본."""
        g = -torch.log(-torch.log(torch.rand_like(self.logw).clamp(1e-12, 1 - 1e-12)))
        n_keep = int(P["keep"] * len(self.logw))
        keep = torch.zeros(len(self.logw), dtype=torch.bool, device=DEV)
        keep[torch.topk(self.logw + g, n_keep).indices] = True
        return self._adj(keep)

    def train_epochs(self, n):
        self.m.train()
        E = len(self.u)
        for _ in range(n):
            Adj = self._pruned()
            perm = torch.randperm(E, device=DEV)
            for s in range(0, E, P["batch"]):
                b = perm[s:s + P["batch"]]
                ub, ip = self.u[b], self.i[b]
                U, I = self.m(Adj, self.G, self.Gu)
                eu = U[ub]
                if self.p["loss"] == "ssm":
                    ineg = torch.randint(0, N_ITEMS, (self.p["n_neg"],), device=DEV)  # 배치 공유 오답
                    loss = self._ssm(eu, I[ip], I[ineg]) + P["mm_w"] * self._ssm(eu, self.m.proj(self.T[ip]), self.m.proj(self.T[ineg]))
                else:
                    ineg = torch.randint(0, N_ITEMS, (len(b),), device=DEV)
                    loss = -nn.functional.logsigmoid((eu * (I[ip] - I[ineg])).sum(1)).mean()
                    Tp = self.m.proj(self.T[ip])
                    Tn = self.m.proj(self.T[ineg])
                    loss = loss - P["mm_w"] * nn.functional.logsigmoid((eu * (Tp - Tn)).sum(1)).mean()
                reg = (self.m.Eu.weight[ub] ** 2).sum() + (self.m.Ei.weight[ip] ** 2).sum() + (self.m.Ei.weight[ineg] ** 2).sum()
                loss = loss + P["reg"] * reg / (2 * len(b))
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.ep += 1

    def _ssm(self, eu, ep, en):
        """sampled softmax: cosine 점수 / τ, 정답이 오답 n_neg개와 동시에 경쟁하는 교차 엔트로피."""
        eu, ep, en = (nn.functional.normalize(x, dim=-1) for x in (eu, ep, en))
        logits = torch.cat([(eu * ep).sum(1, keepdim=True), eu @ en.T], 1) / self.p["tau"]
        return nn.functional.cross_entropy(logits, torch.zeros(len(eu), dtype=torch.long, device=DEV))

    @torch.no_grad()
    def embeddings(self):
        self.m.eval()
        U, I = self.m(self.full, self.G, self.Gu)
        if self.p["loss"] == "ssm":  # 학습 때와 같은 cosine 점수로 순위를 매김
            U, I = nn.functional.normalize(U, dim=-1), nn.functional.normalize(I, dim=-1)
        return U, I

    @torch.no_grad()
    def scores(self, users, U=None, I=None):
        if U is None:
            U, I = self.embeddings()
        S = U[torch.from_numpy(np.asarray(users, np.int64)).to(DEV)] @ I.T
        S[torch.from_numpy(self.X[users].toarray()).to(DEV) > 0] = -torch.inf
        return S

    @torch.no_grad()
    def features(self, u, i):
        """후보 행 (u, i) → (fr_s, fr_rank). 행 순서는 입력과 같음."""
        U, I = self.embeddings()
        u, i = np.asarray(u), np.asarray(i)
        s_out, r_out = np.empty(len(u), np.float32), np.empty(len(u), np.float32)
        order = np.argsort(u, kind="stable")
        us, start = np.unique(u[order], return_index=True)
        end = np.r_[start[1:], len(u)]
        for c in range(0, len(us), CH):
            ub = us[c:c + CH]
            S = self.scores(ub, U, I)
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

    def save(self, path):
        U, I = self.embeddings()
        np.savez(path, U=U.cpu().numpy().astype(np.float16), I=I.cpu().numpy().astype(np.float16), ep=self.ep)
