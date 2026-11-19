"""실험 12 (최상윤) — FREEDOM 방식 그래프 추천을 독립 후보 생성 모델로 평가.

FREEDOM (Zhou & Shen, ACM MM 2023 "A Tale of Two Graphs: Freezing and Denoising Graph Structures for Multimodal
Recommendation")의 핵심 두 가지를 경량으로 구현:
  (1) 상품-상품 kNN 그래프를 상품 정보로 한 번 만들고 고정(freeze): 상품 ID 임베딩을 이 그래프로 한 번 전파해 더함
  (2) 유저-상품 그래프는 차수 기반 간선 제거(degree-sensitive pruning)로 매 에폭 일부 간선만 사용 + LightGCN 2층
  손실: BPR(유저, 최종 상품 표현) + 0.1 × BPR(유저, 텍스트 투영) (FREEDOM의 모달리티 정렬 손실, 텍스트 포함 조건만)
비교 조건 (상품 그래프):
  id        : 상품 그래프 없음 (LightGCN + 간선 제거만)
  text      : 상품명·설명 문장 임베딩(bge-small, 팀 캐시) cosine kNN
  attr      : 속성 유사도(세부 카테고리·브랜드·2단계 카테고리·부서 일치 + 0.1 × 텍스트 cosine로 동점 정리) kNN
  text+attr : 두 그래프 평균
이미지는 제외 (권영훈 VX: 텍스트 이상 정보 없음, 사용자 지시).
참고 기준: EASE(λ=300) 단독 점수 — 같은 평가 도구.

학습: 각 fold의 관측 이력(tr)만. 조기 종료용 검증 = A 유저 관측 이력의 10%를 떼어(학습 그래프에서도 제외) Recall@50.
평가: B1 × fold 42·1·2, sean237333_candeval (B2·평가 정답 미사용).

    python .../sean237333_freedom.py [--conds id text attr text+attr] [--folds 42 1 2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sean237333_candeval as CE  # noqa: E402
from ease import fit_ease  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
import pandas as pd  # noqa: E402

DEV = "cuda"
P = dict(dim=64, layers=2, knn=10, keep=0.9, lr=1e-3, reg=1e-4, batch=4096, max_epochs=300, eval_every=10, patience=5,
         mm_w=0.1)


def norm_rows(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def knn_graph(Sim, k):
    """dense 유사도(GPU) → 대칭 정규화된 kNN 인접행렬 (sparse torch)."""
    Sim = Sim.clone()
    Sim.fill_diagonal_(-torch.inf)
    idx = torch.topk(Sim, k, dim=1).indices
    rows = torch.arange(Sim.shape[0], device=DEV).repeat_interleave(k)
    vals = torch.ones(len(rows), device=DEV)
    Adj = torch.sparse_coo_tensor(torch.stack([rows, idx.reshape(-1)]), vals, Sim.shape).coalesce()
    deg = torch.sparse.sum(Adj, 1).to_dense().clamp(min=1)
    i = Adj.indices()
    v = Adj.values() / deg[i[0]].sqrt() / deg[i[1]].sqrt()
    return torch.sparse_coo_tensor(i, v, Sim.shape).coalesce()


def item_graphs(M, E_st):
    t = time.time()
    Et = torch.from_numpy(norm_rows(E_st).astype(np.float32)).to(DEV)
    text_sim = Et @ Et.T
    attr = torch.zeros_like(text_sim)
    for key, w in (("leaf", 1.0), ("store", 1.0), ("cat2", 0.5), ("dept", 0.25)):
        a = torch.from_numpy(M[key].astype(np.int64)).to(DEV)
        eq = (a[:, None] == a[None, :]) & (a[:, None] >= 0)
        attr += w * eq.float()
        del eq
    attr += 0.1 * text_sim
    g = {"text": knn_graph(text_sim, P["knn"]), "attr": knn_graph(attr, P["knn"])}
    g["text+attr"] = ((g["text"] + g["attr"]) * 0.5).coalesce()
    del text_sim, attr
    torch.cuda.empty_cache()
    log(f"  상품 그래프 생성 ({time.time() - t:.0f}s)")
    return g, Et


class Freedom(nn.Module):
    def __init__(self, n_u, n_i, Ig, feat, use_proj):
        super().__init__()
        self.n_u, self.n_i, self.Ig = n_u, n_i, Ig
        self.Eu = nn.Embedding(n_u, P["dim"])
        self.Ei = nn.Embedding(n_i, P["dim"])
        nn.init.xavier_uniform_(self.Eu.weight)
        nn.init.xavier_uniform_(self.Ei.weight)
        self.feat = feat
        self.proj = nn.Linear(feat.shape[1], P["dim"]) if use_proj else None

    def forward(self, Adj):
        x = torch.cat([self.Eu.weight, self.Ei.weight])
        out = [x]
        for _ in range(P["layers"]):
            x = torch.sparse.mm(Adj, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        u, i = x[:self.n_u], x[self.n_u:]
        if self.Ig is not None:
            i = i + torch.sparse.mm(self.Ig, self.Ei.weight)
        return u, i


def ui_adj(uu, ii, n_u, n_i):
    """유저-상품 이분 그래프의 대칭 정규화 인접행렬."""
    n = n_u + n_i
    r = torch.cat([uu, ii + n_u])
    c = torch.cat([ii + n_u, uu])
    deg = torch.bincount(r, minlength=n).float().clamp(min=1)
    v = 1 / deg[r].sqrt() / deg[c].sqrt()
    return torch.sparse_coo_tensor(torch.stack([r, c]), v, (n, n)).coalesce()


def train_model(cond, fd, A, graphs, Et):
    tr = fd.tr
    rng = np.random.default_rng(2027)
    uu_all, ii_all = tr["user_id"].to_numpy(), tr["item_id"].to_numpy()
    isA = np.isin(uu_all, A)
    hold = isA & (rng.random(len(tr)) < 0.1)       # 조기 종료용: A 유저 이력 10%
    uu = torch.from_numpy(uu_all[~hold]).to(DEV)
    ii = torch.from_numpy(ii_all[~hold]).to(DEV)
    vu = np.unique(uu_all[hold])
    vu = rng.choice(vu, min(5000, len(vu)), replace=False)
    vrow = pd.Series(np.arange(len(vu)), index=vu)
    hm = hold & np.isin(uu_all, vu)
    Gv = torch.zeros((len(vu), N_ITEMS), dtype=torch.bool, device=DEV)
    Gv[torch.from_numpy(vrow[uu_all[hm]].to_numpy()).to(DEV), torch.from_numpy(ii_all[hm]).to(DEV)] = True
    Xtr = sp.csr_matrix((np.ones(int((~hold).sum()), np.float32), (uu_all[~hold], ii_all[~hold])), shape=(N_USERS, N_ITEMS))
    seen_v = torch.from_numpy(Xtr[vu].toarray() > 0).to(DEV)
    nvt = Gv.sum(1).float()

    du = torch.bincount(uu, minlength=N_USERS).float()
    di = torch.bincount(ii, minlength=N_ITEMS).float()
    w = 1 / (du[uu] * di[ii]).sqrt()                 # 차수 기반 간선 유지 확률 (FREEDOM)
    n_keep = int(P["keep"] * len(uu))
    model = Freedom(N_USERS, N_ITEMS, graphs.get(cond), Et, "text" in cond).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    best, best_ep, best_state, bad = -1, 0, None, 0
    for ep in range(1, P["max_epochs"] + 1):
        model.train()
        keep = torch.multinomial(w, n_keep, replacement=False)
        Adj = ui_adj(uu[keep], ii[keep], N_USERS, N_ITEMS)
        perm = torch.randperm(len(uu), device=DEV)
        tot = 0.0
        for a in range(0, len(perm), P["batch"]):
            b = perm[a:a + P["batch"]]
            bu, bi = uu[b], ii[b]
            bj = torch.randint(0, N_ITEMS, (len(b),), device=DEV)
            U, I = model(Adj)
            pu, pi, pj = U[bu], I[bi], I[bj]
            loss = -nn.functional.logsigmoid((pu * pi).sum(1) - (pu * pj).sum(1)).mean()
            if model.proj is not None:
                fi, fj = model.proj(model.feat[bi]), model.proj(model.feat[bj])
                loss = loss + P["mm_w"] * -nn.functional.logsigmoid((pu * fi).sum(1) - (pu * fj).sum(1)).mean()
            reg = (model.Eu.weight[bu].pow(2).sum() + model.Ei.weight[bi].pow(2).sum() + model.Ei.weight[bj].pow(2).sum()) / len(b)
            loss = loss + P["reg"] * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep % P["eval_every"]:
            continue
        model.eval()
        with torch.no_grad():
            U, I = model(ui_adj(uu, ii, N_USERS, N_ITEMS))
            S = (U[torch.from_numpy(vu).to(DEV)] @ I.T).masked_fill(seen_v, -torch.inf)
            top = torch.topk(S, 50, dim=1).indices
            rec = float(torch.gather(Gv, 1, top).sum() / torch.minimum(nvt, torch.tensor(50.0, device=DEV)).sum())
        log(f"    [{cond}] 에폭 {ep}: 손실 {tot / len(uu):.4f}, 검증 Recall@50 {rec:.4f}")
        if rec > best + 1e-5:
            best, best_ep, bad = rec, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        U, I = model(ui_adj(uu, ii, N_USERS, N_ITEMS))
    log(f"  [{cond}] fold {fd.o}: 가장 좋은 에폭 {best_ep}, 검증 Recall@50 {best:.4f}")
    return U, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["id", "text", "attr", "text+attr"])
    ap.add_argument("--tag", default="freedom")
    args = ap.parse_args()
    t0 = time.time()
    A, *_ = setup()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    graphs, Et = item_graphs(M, E_st)
    acc = None
    for fd in CE.Folds():
        users = torch.from_numpy(fd.users).to(DEV)
        B = torch.from_numpy(fit_ease(fd.X, 300.0)).to(DEV)            # 참고 기준: EASE λ=300
        Xu = torch.from_numpy(fd.X[fd.users].toarray()).to(DEV)
        acc = CE.evaluate("EASE(참고)", Xu @ B, fd, acc)
        del B, Xu
        for cond in args.conds:
            t = time.time()
            U, I = train_model(cond, fd, A, graphs, Et)
            S = U[users] @ I.T
            torch.save({"U": U[users].cpu(), "I": I.cpu()}, OUTPUT_DIR / f"sean237333_{args.tag}_{cond}_o{fd.o}.pt")
            acc = CE.evaluate(f"FREEDOM-{cond}", S, fd, acc)
            log(f"  [{cond}] fold {fd.o} 평가 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
            del U, I, S
            torch.cuda.empty_cache()
    CE.report(acc, args.tag)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
