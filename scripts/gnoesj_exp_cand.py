"""실험 3단계 준비 (B1 후보 다양화 여지 측정) — 담당: gnoesj (최재성)

현재 후보(RP3β∪EASE top150 + 순서 top30)에 없는 val 정답이, 다른 추천기 top-N을 더하면 몇 개 잡히는지 센다.
후보 recall 상한이 랭커 점수의 천장이므로, 늘릴 가치가 있는 출처를 먼저 고른다.

    python scripts/gnoesj_exp_cand.py
"""
import numpy as np
import pandas as pd
from gnoesj_exp_harness import load_M, log, record, train
from gnoesj_features import FeatureBuilder

from src.config import K, N_ITEMS, OUTPUT_DIR
from src.split import split_per_user

NS = (20, 50, 100)


def main():
    tr, va = split_per_user(train)
    F = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v4.pkl")[["user_id", "item_id"]]
    denom = va.groupby("user_id").size().clip(upper=K).sum()
    key = lambda u, i: u.astype(np.int64) * N_ITEMS + i
    in_F = np.isin(key(va["user_id"].to_numpy(), va["item_id"].to_numpy()),
                   key(F["user_id"].to_numpy(), F["item_id"].to_numpy()))
    miss = va[~in_F]
    log(f"현재 상한 {in_F.sum() / denom:.4f}, 후보 밖 정답 {len(miss):,}개")
    fb = FeatureBuilder(tr, load_M(), use_order=False)
    src = {
        "ItemKNN": lambda Xb, ub: (Xb @ fb.W_knn).toarray(),
        "RP3β(최근 가중)": lambda Xb, ub: (fb.Xrec[ub] @ fb.W_rp3).toarray(),
        "BPR": lambda Xb, ub: fb.P[ub] @ fb.Q.T + fb.bq,
        "같은 날": lambda Xb, ub: (Xb @ fb.W_sd).toarray(),
        "텍스트(st)": lambda Xb, ub: fb.U_emb["st"][ub] @ fb.emb["st"].T,
        "텍스트(lsa)": lambda Xb, ub: fb.U_emb["lsa"][ub] @ fb.emb["lsa"].T,
    }
    users = np.sort(miss["user_id"].unique())
    mk = key(miss["user_id"].to_numpy(), miss["item_id"].to_numpy())
    Fk = np.sort(key(F["user_id"].to_numpy(), F["item_id"].to_numpy()))
    hits = {name: {n: 0 for n in NS} for name in src}
    added = {name: {n: 0 for n in NS} for name in src}
    for s in range(0, len(users), 1024):
        ub = users[s:s + 1024]
        Xb = fb.X[ub]
        r_, c_ = np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices
        for name, f in src.items():
            A = np.asarray(f(Xb, ub), dtype=np.float32)
            A[r_, c_] = -np.inf
            top = np.argsort(-A, axis=1)[:, :max(NS)]
            for n in NS:
                kk = key(np.repeat(ub, n), top[:, :n].ravel())
                new = ~np.isin(kk, Fk)
                added[name][n] += new.sum()
                hits[name][n] += np.isin(kk[new], mk).sum()
    for name in src:
        for n in NS:
            log(f"{name:<14} top{n:<4} 새 후보 {added[name][n] / len(users):6.1f}개/유저  "
                f"새 정답 {hits[name][n]:,}  상한 +{hits[name][n] / denom:.4f}")
            record(name=f"B1 후보 여지 {name} top{n}", new_hits=int(hits[name][n]),
                   bound_gain=round(hits[name][n] / denom, 5), new_per_user=round(added[name][n] / len(users), 1))


if __name__ == "__main__":
    main()
