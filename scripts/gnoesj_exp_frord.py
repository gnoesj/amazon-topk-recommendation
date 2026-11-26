"""실험: 파일 순서 유저 그래프를 넣은 FREEDOM (25단계) — 담당: gnoesj (최재성)

팀에서 "새 정보"로 리더보드를 올린 것은 FREEDOM(콘텐츠 상품 그래프 + 협업 그래프)뿐이고, 가장 큰 단일 신호는
파일 순서 이웃(Ordering Artifact, 교수님 공지로 이번 대회에 한해 허용)이다. 지금 순서 정보는 "이웃이 이 상품을 몇 명 샀나"
같은 수작업 feature로만 쓴다. 이 실험은 순서를 그래프 간선으로 넣어 "이웃이 산 상품과 비슷한 상품"까지 전파되게 한다.

  (F)   FREEDOM — Zhou & Shen, "A Tale of Two Graphs" (ACM MM 2023)를 직접 구현
        · 상품-상품 그래프(고정): bge-small 텍스트 cosine kNN과 속성(세부 카테고리·브랜드·2단계 카테고리·부서) 일치 kNN의 평균
        · 유저-상품 그래프: 매 에폭 차수 기반 간선 제거(간선 90% 유지, 1/√(d_u·d_i) 비례) + LightGCN 2층
        · 손실: BPR + 0.1·BPR(유저, 텍스트 투영)
  (F+O) (F) + 파일 순서 유저-유저 그래프(고정): 앞뒤 ORD_K명, 가중치 1/거리, 대칭 정규화.
        LightGCN 출력 유저 표현을 u ← u + Ug·u 로 한 번 전파 (상품 쪽 i ← i + Ig·Ei 와 대칭인 구조)

평가 ① 단독: fold 42 B 유저, 이미 본 상품 제외 Recall@20·50, v5 후보 밖 새 정답 수
     ② 랭커: v5 LightGBM(A3, 시드 42)에 점수·순위 feature 2개를 넣고 v5 / v5+F / v5+F+O paired bootstrap
학습은 각 fold의 관측 이력(tr)만 쓴다. 조기 종료 없이 60 에폭 고정(권영훈 V10이 A 유저 검증으로 정한 값).

    python scripts/gnoesj_exp_frord.py --time-only     # 1 에폭 속도 측정
    python scripts/gnoesj_exp_frord.py                 # 전체 (fold 42·1·2 × F, F+O → 랭커 비교)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gnoesj_ranker as R  # noqa: E402
from gnoesj_exp_harness import Bench, add_rank, log, train  # noqa: E402
from gnoesj_features import load_block_rank, load_meta_arrays, load_st_embeddings  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.split import split_per_user  # noqa: E402

P = dict(dim=64, layers=2, knn=10, keep=0.9, lr=1e-3, reg=1e-4, batch=8192, epochs=60, mm_w=0.1)
ORD_K = 5
A3 = dict(num_leaves=31, min_child_samples=300, feature_fraction=0.9, lambda_l2=10.0, learning_rate=0.03)
torch.set_num_threads(8)


def sym_norm(rows, cols, vals, n):
    A = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()
    i, v = A.indices(), A.values()
    deg = torch.zeros(n).index_add_(0, i[0], v).clamp(min=1e-9)
    return torch.sparse_coo_tensor(i, v / deg[i[0]].sqrt() / deg[i[1]].sqrt(), (n, n)).coalesce()


def knn_edges(sim_rows, k, n, chunk=2048):
    """sim_rows(s, e) → (e−s, n) 유사도. 행마다 자기 자신 제외 상위 k개 (대칭화)."""
    r, c = [], []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = sim_rows(s, e)
        S[torch.arange(e - s), torch.arange(s, e)] = -torch.inf
        idx = torch.topk(S, k, dim=1).indices
        r.append(torch.arange(s, e).repeat_interleave(k))
        c.append(idx.reshape(-1))
    r, c = torch.cat(r), torch.cat(c)
    rows, cols = torch.cat([r, c]), torch.cat([c, r])
    return rows, cols


def item_graph():
    M = load_meta_arrays()
    Et = torch.from_numpy(load_st_embeddings()).float()
    Et = Et / Et.norm(dim=1, keepdim=True).clamp(min=1e-9)
    attrs = [(torch.from_numpy(np.asarray(M[k]).astype(np.int64)), w)
             for k, w in (("leaf", 1.0), ("store", 1.0), ("cat2", 0.5), ("dept", 0.25))]

    def text(s, e):
        return Et[s:e] @ Et.T

    def attr(s, e):
        S = 0.1 * (Et[s:e] @ Et.T)
        for a, w in attrs:
            S += w * ((a[s:e, None] == a[None, :]) & (a[s:e, None] >= 0)).float()
        return S

    gs = []
    for fn in (text, attr):
        r, c = knn_edges(fn, P["knn"], N_ITEMS)
        gs.append(sym_norm(r, c, torch.ones(len(r)), N_ITEMS))
    return ((gs[0] + gs[1]) * 0.5).coalesce(), Et


def order_graph():
    """파일 순서상 앞뒤 ORD_K명과 1/거리 가중 간선 (고정)."""
    rank = load_block_rank()
    U = torch.from_numpy(np.argsort(rank).astype(np.int64))
    r, c, v = [], [], []
    for d in range(1, ORD_K + 1):
        r.append(U[:-d])
        c.append(U[d:])
        v.append(torch.full((len(U) - d,), 1.0 / d))
    r, c, v = torch.cat(r), torch.cat(c), torch.cat(v)
    return sym_norm(torch.cat([r, c]), torch.cat([c, r]), torch.cat([v, v]), N_USERS)


def ui_adj(uu, ii):
    n = N_USERS + N_ITEMS
    r, c = torch.cat([uu, ii + N_USERS]), torch.cat([ii + N_USERS, uu])
    deg = torch.bincount(r, minlength=n).float().clamp(min=1)
    return torch.sparse_coo_tensor(torch.stack([r, c]), 1 / deg[r].sqrt() / deg[c].sqrt(), (n, n)).coalesce()


class Freedom(nn.Module):
    def __init__(self, Ig, Ug, feat):
        super().__init__()
        self.Ig, self.Ug, self.feat = Ig, Ug, feat
        self.Eu, self.Ei = nn.Embedding(N_USERS, P["dim"]), nn.Embedding(N_ITEMS, P["dim"])
        nn.init.xavier_uniform_(self.Eu.weight)
        nn.init.xavier_uniform_(self.Ei.weight)
        self.proj = nn.Linear(feat.shape[1], P["dim"])

    def forward(self, Adj):
        x = torch.cat([self.Eu.weight, self.Ei.weight])
        out = [x]
        for _ in range(P["layers"]):
            x = torch.sparse.mm(Adj, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        u, i = x[:N_USERS], x[N_USERS:] + torch.sparse.mm(self.Ig, self.Ei.weight)
        if self.Ug is not None:
            u = u + torch.sparse.mm(self.Ug, u)
        return u, i


def fit(tr, Ig, Et, Ug, epochs, seed=0):
    torch.manual_seed(seed)
    uu = torch.from_numpy(tr["user_id"].to_numpy().astype(np.int64))
    ii = torch.from_numpy(tr["item_id"].to_numpy().astype(np.int64))
    du = torch.bincount(uu, minlength=N_USERS).float()
    di = torch.bincount(ii, minlength=N_ITEMS).float()
    w = 1 / (du[uu] * di[ii]).sqrt()
    n_keep = int(P["keep"] * len(uu))
    model = Freedom(Ig, Ug, Et)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    for ep in range(1, epochs + 1):
        t = time.time()
        model.train()
        keep = torch.multinomial(w, n_keep, replacement=False)
        Adj = ui_adj(uu[keep], ii[keep])
        perm = torch.randperm(len(uu))
        tot = 0.0
        for a in range(0, len(perm), P["batch"]):
            b = perm[a:a + P["batch"]]
            bu, bi = uu[b], ii[b]
            bj = torch.randint(0, N_ITEMS, (len(b),))
            Uo, Io = model(Adj)
            pu = Uo[bu]
            loss = -nn.functional.logsigmoid((pu * Io[bi]).sum(1) - (pu * Io[bj]).sum(1)).mean()
            fi, fj = model.proj(model.feat[bi]), model.proj(model.feat[bj])
            loss = loss + P["mm_w"] * -nn.functional.logsigmoid((pu * fi).sum(1) - (pu * fj).sum(1)).mean()
            reg = (model.Eu.weight[bu].pow(2).sum() + model.Ei.weight[bi].pow(2).sum()
                   + model.Ei.weight[bj].pow(2).sum()) / len(b)
            loss = loss + P["reg"] * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep == 1 or ep % 10 == 0:
            log(f"    에폭 {ep}: 손실 {tot / len(uu):.4f} ({time.time() - t:.1f}s)")
    model.eval()
    with torch.no_grad():
        Uo, Io = model(ui_adj(uu, ii))
    return Uo.numpy(), Io.numpy()


def path(cond, s):
    return OUTPUT_DIR / f"gnoesj_frord_{cond}_s{s}.npz"


def standalone(U, I, tr, va, cand, users):
    """users의 이미 본 상품 제외 Recall@20·50과 v5 후보 밖 새 정답(@50)."""
    seen = tr.groupby("user_id").item_id.apply(np.array)
    gt = va.groupby("user_id").item_id.apply(set)
    h = {20: 0, 50: 0}
    den = {20: 0, 50: 0}
    new50 = 0
    for s in range(0, len(users), 2048):
        ub = users[s:s + 2048]
        S = U[ub] @ I.T
        for j, u in enumerate(ub):
            S[j, seen.get(u, [])] = -np.inf
        top = np.argpartition(-S, 50, axis=1)[:, :50]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1), 1)
        for j, u in enumerate(ub):
            g = gt.get(u, set())
            for k in (20, 50):
                h[k] += len(g & set(top[j, :k]))
                den[k] += min(len(g), k)
            new50 += len((g & set(top[j])) - cand.get(u, set()))
    return h[20] / den[20], h[50] / den[50], new50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=P["epochs"])
    args = ap.parse_args()
    t0 = time.time()
    Ig, Et = item_graph()
    Ug = order_graph()
    log(f"그래프 준비: 상품 간선 {Ig._nnz():,}, 순서 간선 {Ug._nnz():,} ({time.time() - t0:.0f}s)")
    if args.time_only:
        tr, _ = split_per_user(train, seed=42)
        for cond, ug in (("F", None), ("FO", Ug)):
            t = time.time()
            fit(tr, Ig, Et, ug, 1)
            log(f"[{cond}] 1 에폭 {time.time() - t:.0f}s → {args.epochs} 에폭 예상 {(time.time() - t) * args.epochs / 60:.0f}분")
        return

    for s in (42, 1, 2):
        tr, va = split_per_user(train, seed=s)
        for cond, ug in (("F", None), ("FO", Ug)):
            if path(cond, s).exists():
                continue
            t = time.time()
            log(f"[{cond}] fold {s} 학습 시작")
            U, I = fit(tr, Ig, Et, ug, args.epochs)
            np.savez(path(cond, s), U=U.astype(np.float32), I=I.astype(np.float32))
            log(f"[{cond}] fold {s} 완료 ({(time.time() - t) / 60:.0f}분)")

    # ① 단독 비교 (fold 42 B 유저)
    bench_probe = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v5.pkl")[["user_id", "item_id"]]
    tr, va = split_per_user(train, seed=42)
    users = np.array(sorted(va.user_id.unique()))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    B = np.setdiff1d(users, A)
    cand = bench_probe[bench_probe.user_id.isin(B)].groupby("user_id").item_id.apply(set).to_dict()
    del bench_probe
    for cond in ("F", "FO"):
        z = np.load(path(cond, 42))
        r20, r50, n50 = standalone(z["U"], z["I"], tr, va, cand, B)
        log(f"[단독] {cond:<3} B 유저 Recall@20 {r20:.5f}  Recall@50 {r50:.5f}  v5 후보 밖 새 정답@50 {n50:,}")

    # ② 랭커 비교
    order = iter((42, 1, 2))  # Bench는 SEEDS = (42, 1, 2) 순서로 fold를 불러온다

    def add(F, tr_):
        s = next(order)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        for cond in ("F", "FO"):
            z = np.load(path(cond, s))
            F[f"s_fr{cond}"] = np.einsum("ij,ij->i", z["U"][u], z["I"][i]).astype(np.float32)
            add_rank(F, f"s_fr{cond}")
        return F

    R.VERSION = "v5"
    bench = Bench(add=add, version="v5")
    base = bench.base
    base = [c for c in base if "frF" not in c and "frFO" not in c]
    p = {**A3, "seed": 42}
    r0 = bench.run("v5 (기준)", base, p)
    r1 = bench.run("v5 + FREEDOM", base + ["s_frF", "r_s_frF"], p)
    r2 = bench.run("v5 + FREEDOM+순서", base + ["s_frFO", "r_s_frFO"], p)
    r3 = bench.run("v5 + 둘 다", base + ["s_frF", "r_s_frF", "s_frFO", "r_s_frFO"], p)
    bench.compare(r0["pred"], r1["pred"], "FREEDOM − v5")
    bench.compare(r0["pred"], r2["pred"], "FREEDOM+순서 − v5")
    bench.compare(r1["pred"], r2["pred"], "FREEDOM+순서 − FREEDOM")
    bench.compare(r1["pred"], r3["pred"], "둘 다 − FREEDOM")
    log(f"완료 ({(time.time() - t0) / 60:.0f}분)")


if __name__ == "__main__":
    main()
