"""[순서 정보] 상품 간 순서 유사성 그래프 독립 평가 (최상윤) — 학습 없음.

교수님 공지 범위(순서 정보를 특징으로 활용) 안의 실험, 일반 방법론 개선과 따로 기록.
그래프: C = Xᵀ · A_w · X  (X: 그 fold 관측 이력, A_w: 블록 순서 ±w 이웃 행렬, 대각 0 = 자기 자신 제외)
  → C_ij = '상품 i를 산 유저'와 '상품 j를 산 다른 유저'가 순서상 ±w 안에 있는 쌍의 수. 같은 유저 안 공동구매는 A_w 대각이
    0이라 들어가지 않음. 같은 상품 대각 C_ii도 0으로 둠.
정규화: raw(개수), cos(C_ij / √(pop_i·pop_j)), lift(C_ij / ((pop_i+20)·(pop_j+20)) — 기댓값 대비, 구매자 적은 상품의 우연한 큰 값 완화).
유저 점수: S_u = X_u · Cn 에서 '유저 자신의 이웃'이 만든 몫을 뺌 (그 몫은 기존 ord_cnt와 같은 정보):
  자신 몫_uj = Σ_i X_ui · Cn_ij 중 C_ij에 u 자신이 기여한 부분 = (Σ_i X_ui·a_i) · (A_w X)_uj · b_j  (정규화가 a_i·b_j로 분리되므로 정확)
비교: 무작위 순서 대조(같은 계산, 순서만 섞음), EASE(λ=300), RP3β(α=0.4, β=0.3, 팀 설정), FREEDOM(실험 14 임베딩),
      같은 유저 공동구매 cosine(XᵀX). 지표: candeval 독립 평가 + 상위 50 겹침 + 추천 상품 인기도.

    python .../sean237333_ordgraph.py [--w 30]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sean237333_candeval as CE  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
from ease import fit_ease  # noqa: E402
from gnoesj_features import _neighbor_matrix, load_block_rank, log  # noqa: E402
from gnoesj_rp3b import RP3b  # noqa: E402

from src.config import N_ITEMS, N_USERS  # noqa: E402

DEV = CE.DEV
TOPN = 50
BLOCK = 2048


def sp2torch(M):
    M = M.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
                                   torch.from_numpy(M.data), size=M.shape, device=DEV)


def order_graph(X, rank, w):
    """C = Xᵀ A_w X (상품 × 상품, GPU dense), AX = A_w X (유저 × 상품, scipy)."""
    A = _neighbor_matrix(rank, w)                       # 대각 0 (offset 0 제외)
    AX = (A @ X).tocsc().astype(np.float32)
    Xt = sp2torch(X.T)
    C = torch.zeros((N_ITEMS, N_ITEMS), device=DEV)
    for a in range(0, N_ITEMS, BLOCK):
        blk = torch.from_numpy(AX[:, a:a + BLOCK].toarray()).to(DEV)
        C[:, a:a + BLOCK] = Xt @ blk
        del blk
    C.fill_diagonal_(0)
    return C, AX.tocsr()


def norm_vecs(kind, pop, w):
    p = torch.from_numpy(np.maximum(pop, 1).astype(np.float32)).to(DEV)
    if kind == "raw":
        return torch.ones_like(p), torch.ones_like(p), 1.0
    if kind == "cos":
        return p.rsqrt(), p.rsqrt(), 1.0
    return 1 / (p + 20), 1 / (p + 20), N_USERS / (2 * w)   # lift (평활)


def user_scores(C, AX, Xu_t, users, pop, kind, w):
    a, b, s = norm_vecs(kind, pop, w)
    S = (Xu_t @ (a[:, None] * C * b[None, :])) * s
    own = (Xu_t @ a)[:, None] * torch.from_numpy(AX[users].toarray()).to(DEV) * b[None, :] * s
    return (S - own).clamp_min(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    rank = load_block_rank()
    rank_rand = np.empty(N_USERS, np.int64)
    rank_rand[np.random.default_rng(0).permutation(N_USERS)] = np.arange(N_USERS)
    acc, tops, pops = None, {}, {}
    for fd in CE.Folds():
        users = fd.users
        X = fd.X.tocsr()
        Xu_t = torch.from_numpy(X[users].toarray()).to(DEV)
        pop = fd.pop
        logpop = torch.from_numpy(np.log1p(pop).astype(np.float32)).to(DEV)
        S_all = {}
        for tag, rk in (("순서", rank), ("무작위", rank_rand)):
            C, AX = order_graph(X, rk, args.w)
            for kind in ("raw", "cos", "lift"):
                S_all[f"{tag}그래프-{kind}"] = user_scores(C, AX, Xu_t, users, pop, kind, args.w)
            del C
            torch.cuda.empty_cache()
        B = torch.from_numpy(fit_ease(X, 300.0)).to(DEV)
        S_all["EASE"] = Xu_t @ B
        del B
        W = RP3b(X).weights(0.4, 0.3)
        S_all["RP3β"] = torch.from_numpy((X[users] @ W).toarray()).to(DEV)
        emb = E14.fold_embed(fd.o, None, None, None)
        S_all["FREEDOM"] = emb["U"][torch.from_numpy(users)].to(DEV) @ emb["I"].to(DEV).T
        Cc = torch.from_numpy((X.T @ X).toarray().astype(np.float32)).to(DEV)
        Cc.fill_diagonal_(0)
        p = torch.from_numpy(np.maximum(pop, 1).astype(np.float32)).to(DEV).rsqrt()
        S_all["공동구매-cos"] = Xu_t @ (p[:, None] * Cc * p[None, :])
        del Cc
        for nm, S in S_all.items():
            acc = CE.evaluate(nm, S, fd, acc)
            top = torch.topk(S.float().masked_fill(fd.seen, -torch.inf), TOPN, dim=1).indices
            tops.setdefault(nm, []).append(top.cpu())
            pops[nm] = pops.get(nm, 0) + float(logpop[top].mean()) / len(CE.FOLDS)
        del S_all, Xu_t
        torch.cuda.empty_cache()
        log(f"  fold {fd.o} 완료 ({time.time() - t0:.0f}s)")
    CE.report(acc, f"ordgraph_w{args.w}")
    names = list(tops)
    rows = []
    for a in names:
        r = {"model": a, "추천 상위 50 평균 log(1+인기도)": pops[a]}
        for b in ("EASE", "RP3β", "FREEDOM", "공동구매-cos", "순서그래프-cos"):
            ov = []
            for ta, tb in zip(tops[a], tops[b]):
                ov.append(np.mean([len(set(x.tolist()) & set(y.tolist())) / TOPN for x, y in zip(ta, tb)]))
            r[f"겹침 {b}"] = float(np.mean(ov))
        rows.append(r)
    pd.set_option("display.width", 250)
    log(f"== 상위 {TOPN} 겹침·인기도 편향\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
