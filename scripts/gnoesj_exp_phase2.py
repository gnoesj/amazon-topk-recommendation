"""실험 2단계 (추천 모델 feature 추가) — 담당: gnoesj (최재성)

B2: iALS (implicit ALS) 점수 — 먼저 seed 42 분할에서 dim·α·λ 탐색
B4: 설정이 다른 CF — EASE λ=1000(인기 쪽), P3(RP3β α=1, β=0)
B5: 아이템 전이 — 유저 이력을 시간순으로 놓고 "A 다음 B" 빈도 (최근 3개 기준 / 전체 이력 기준)
B6: 메타 보강 — 후보와 유저 최근 5개 아이템의 브랜드·카테고리 일치 수
→ 그룹별 ablation, 전체가 v4보다 THRESH 이상 좋으면 제출 파일 생성

    python scripts/gnoesj_exp_phase2.py
"""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from gnoesj_ease import fit_ease
from gnoesj_exp_harness import THRESH, Bench, add_rank, gather, log, record, to_X, train
from gnoesj_features import load_meta_arrays
from gnoesj_mf import fit_ials
from gnoesj_rp3b import RP3b

from src.config import N_ITEMS, N_USERS
from src.metrics import gt_from_df, recall_at_k
from src.split import split_per_user
from src.topk import topk_batched

# tune_ials() 결과(11/15): dim64 α20 λ10 8it 0.03535 (78s) / dim128 12it 0.03690 (1472s) → 속도 때문에 dim64 사용
IALS = dict(dim=64, alpha=20.0, reg=10.0, iters=12)
G = {"B2 iALS": ["s_ials", "r_s_ials"],
     "B4 EASE1k·P3": ["s_ease1k", "r_s_ease1k", "s_p3", "r_s_p3"],
     "B5 아이템 전이": ["s_trn", "r_s_trn", "s_trs", "r_s_trs"],
     "B6 최근 메타": ["n_store_l5", "n_leaf_l5", "n_cat2_l5"]}
META = load_meta_arrays()


def tune_ials():
    tr, va = split_per_user(train)
    gt = gt_from_df(va)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    X = to_X(tr)
    best = (0, None)
    grid = [(64, a, r) for a in (5.0, 20.0, 50.0) for r in (1.0, 10.0)]
    for d, a, r in grid:
        t = time.time()
        P, Q = fit_ials(X, d, a, r, iters=8)
        s = recall_at_k(topk_batched(lambda us: P[us] @ Q.T, users, X), gt)
        log(f"iALS dim={d} alpha={a} reg={r}  Recall@20={s:.5f} ({time.time() - t:.0f}s)")
        record(name=f"iALS 단독 dim={d} a={a} reg={r} 8it", recall=round(s, 5))
        best = max(best, (s, (d, a, r)), key=lambda z: z[0])
    d, a, r = best[1]
    for d2 in (128,):
        t = time.time()
        P, Q = fit_ials(X, d2, a, r, iters=12)
        s = recall_at_k(topk_batched(lambda us: P[us] @ Q.T, users, X), gt)
        log(f"iALS dim={d2} alpha={a} reg={r} 12it  Recall@20={s:.5f} ({time.time() - t:.0f}s)")
        record(name=f"iALS 단독 dim={d2} a={a} reg={r} 12it", recall=round(s, 5))
        if s > best[0]:
            best, d = (s, (d2, a, r)), d2
    IALS.update(dim=d, alpha=a, reg=r)
    log(f"iALS 선택: {IALS} (단독 {best[0]:.5f})")


def last_k(tr, k, decay=None):
    d = tr.sort_values(["user_id", "timestamp"])
    pos = d.groupby("user_id").cumcount(ascending=False).to_numpy()
    d = d[pos < k]
    w = np.ones(len(d), np.float32) if decay is None else (decay ** pos[pos < k]).astype(np.float32)
    return sp.csr_matrix((w, (d["user_id"], d["item_id"])), shape=(N_USERS, N_ITEMS))


def transitions(tr):
    d = tr.sort_values(["user_id", "timestamp"])
    u, it = d["user_id"].to_numpy(), d["item_id"].to_numpy()
    same = u[1:] == u[:-1]
    T = sp.csr_matrix((np.ones(same.sum(), np.float32), (it[:-1][same], it[1:][same])), shape=(N_ITEMS, N_ITEMS))
    T.setdiag(0)
    T.eliminate_zeros()
    return (sp.diags(1 / (np.asarray(T.sum(1)).ravel() + 1)) @ T).tocsr()


def attr_match(F, L, codes):
    oh = sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), codes)))
    U = (L @ oh).tocsr()
    return np.asarray(U[F["user_id"].to_numpy(), codes[F["item_id"].to_numpy()]]).ravel().astype(np.float32)


def add(F, tr):
    t = time.time()
    X = to_X(tr)
    P, Q = fit_ials(X, IALS["dim"], IALS["alpha"], IALS["reg"], IALS["iters"])
    F["s_ials"] = gather(F, lambda ub: P[ub] @ Q.T)
    del P, Q
    B = fit_ease(X, 1000)
    F["s_ease1k"] = gather(F, lambda ub: np.asarray(X[ub] @ B))
    del B
    W = RP3b(X).weights(1.0, 0.0)
    F["s_p3"] = gather(F, lambda ub: (X[ub] @ W).toarray())
    Tn = transitions(tr)
    Ts = (Tn + Tn.T).tocsr()
    L3 = last_k(tr, 3, decay=0.5)
    F["s_trn"] = gather(F, lambda ub: (L3[ub] @ Tn).toarray())
    F["s_trs"] = gather(F, lambda ub: (X[ub] @ Ts).toarray())
    L5 = last_k(tr, 5)
    for k in ("store", "leaf", "cat2"):
        F[f"n_{k}_l5"] = attr_match(F, L5, np.asarray(META[k]))
    for c in ("s_ials", "s_ease1k", "s_p3", "s_trn", "s_trs"):
        add_rank(F, c)
    log(f"  B2/B4/B5/B6 feature ({time.time() - t:.0f}s)")
    return F


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="iALS dim·α·λ 탐색부터 (약 35분)")
    if ap.parse_args().tune:
        tune_ials()
    B = Bench(add)
    new = sum(G.values(), [])
    base = [c for c in B.base if c not in new]
    log("정답/비정답 평균:\n" + B.FB.groupby("y")[new].mean().round(4).T.to_string())
    r0 = B.run("v4 (기준)", base)
    for g, cols in G.items():
        B.run(f"+ {g}", base + cols)
    r_all = B.run("+ B2·B4·B5·B6 전부", base + new)
    for g, cols in G.items():
        B.run(f"전부 − {g}", [c for c in base + new if c not in cols])
    log(f"2단계: 전부 {r_all['r']:.5f} (기준 {r0['r']:.5f}, {r_all['r'] / r0['r'] - 1:+.1%})")
    if r_all["r"] - r0["r"] >= THRESH:
        B.make_submission("gnoesj_exp_p2", [r_all])
    else:
        log("기준 대비 노이즈 이내 → 제출 파일 만들지 않음")


if __name__ == "__main__":
    main()
