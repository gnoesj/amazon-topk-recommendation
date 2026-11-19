"""[순서 정보] 파일 정렬 구조·상품 중심 진단 (최상윤) — 모델 학습 없음, 정답 미사용 (구조 기술 통계).

교수님 공지 범위(순서 정보를 특징으로 활용) 안의 분석, 일반 방법론 개선과 따로 기록.
관측 이력은 fold 42의 tr(유저별 90%)만 사용 — 이후 feature로 쓸 때와 같은 조건. 모든 지표는 무작위 순서 대조군과 비교.
재사용(다시 하지 않음): 활동 시점·user_id·리뷰 수와 순서의 관계(최재성 12-1, 관계 없음), 시간 창 공동구매(권영훈 VX).

A) 거리별 유사도 (d = 1·2·3·5·10·20·50·100·300·1000, 무작위 순서): 상품 Jaccard, 상품 1개 이상 공유 비율,
   세부 카테고리(leaf)·2단계 카테고리(cat2)·브랜드(store) 분포 cosine, 텍스트 임베딩(bge 평균) cosine, 이력 길이 순위 상관.
   → 상품 겹침보다 카테고리·임베딩 유사도가 더 멀리 이어지면 '집단' 구조의 근거.
B) 인접 유사도 수열의 자기상관 (lag 1~20) — 집단(연속 구간)이 있으면 높은 유사도가 연달아 나타남. 무작위 순서와 비교.
C) 연속 구간: '다음 k명 안에 상품을 공유하는 유저가 있음'으로 이은 구간 길이 분포 (k = 1·3), 무작위 순서와 비교.
D) 상품 중심: 구매자 20명 이상 상품마다 구매자 위치의 군집 지수 = (실제로 ±30 안에 다른 구매자가 있는 구매자 비율)
   ÷ (같은 구매자 수를 무작위 위치에 놓았을 때 기댓값). 분포·인기도와의 관계, 무작위 순서 대조.
   상품별 군집 지수는 fold 42·1·2 각각 저장 → 이후 정답 밀도 층화 분석에 사용.

    python .../sean237333_ordstruct.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gnoesj_features import load_block_rank, log  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

DISTS = (1, 2, 3, 5, 10, 20, 50, 100, 300, 1000)
WIN = 30
MIN_POP = 20


def rownorm(M):
    M = sp.csr_matrix(M, dtype=np.float32)
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
    return sp.diags(1 / np.maximum(n, 1e-9)) @ M


def onehot(codes):
    codes = np.asarray(codes)
    return sp.csr_matrix((np.ones(len(codes), np.float32), (np.arange(len(codes)), codes)), shape=(len(codes), codes.max() + 1))


def pair_stats(seq, X, P, E, L, d):
    """seq: 위치 → 유저. 위치 p와 p+d 유저 쌍의 평균 지표."""
    a, b = seq[:-d], seq[d:]
    Xa, Xb = X[a], X[b]
    inter = np.asarray(Xa.multiply(Xb).sum(1)).ravel()
    la, lb = L[a], L[b]
    out = {"d": d, "Jaccard": float(np.mean(inter / (la + lb - inter))), "공유≥1": float(np.mean(inter > 0))}
    for nm, Pm in P.items():
        out[f"{nm} cos"] = float(np.mean(np.asarray(Pm[a].multiply(Pm[b]).sum(1)).ravel()))
    out["임베딩 cos"] = float(np.mean(np.sum(E[a] * E[b], 1)))
    out["이력 길이 ρ"] = float(spearmanr(la, lb)[0])
    return out


def acf(x, lags):
    x = (x - x.mean()) / x.std()
    return [float(np.mean(x[:-k] * x[k:])) for k in lags]


def run_lengths(linked):
    """linked[p] = p와 p+1이 같은 구간. 구간 길이(유저 수) 배열."""
    br = np.flatnonzero(~linked)
    ends = np.r_[br, len(linked)]
    starts = np.r_[0, br + 1]
    return ends - starts + 1


def cluster_index(X, pos_of_user, n):
    """상품별 군집 지수 (구매자 MIN_POP명 이상). 기댓값: 다른 구매자 m−1명이 균일 무작위일 때 ±WIN 안에 1명 이상 있을 확률."""
    Xc = X.tocsc()
    ci = np.full(N_ITEMS, np.nan, np.float32)
    pop = np.diff(Xc.indptr)
    for j in np.flatnonzero(pop >= MIN_POP):
        p = np.sort(pos_of_user[Xc.indices[Xc.indptr[j]:Xc.indptr[j + 1]]])
        gap_l = np.r_[np.inf, np.diff(p)]
        gap_r = np.r_[np.diff(p), np.inf]
        obs = np.mean(np.minimum(gap_l, gap_r) <= WIN)
        m = len(p)
        exp = 1 - (1 - 2 * WIN / n) ** (m - 1)
        ci[j] = obs / exp
    return ci, pop


def main() -> None:
    t0 = time.time()
    train = load_train()
    rank = load_block_rank()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    rng = np.random.default_rng(0)
    seq_true = np.argsort(rank)
    seq_rand = rng.permutation(N_USERS)

    tr, _ = split_per_user(train, seed=42)
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"], tr["item_id"])), shape=(N_USERS, N_ITEMS))
    X.data[:] = 1
    L = np.asarray(X.sum(1)).ravel()
    P = {k: rownorm(X @ onehot(M[k])) for k in ("leaf", "cat2", "store")}
    E = np.asarray(rownorm(X) @ E_st)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    log(f"준비 ({time.time() - t0:.0f}s)")

    # A) 거리별 유사도
    rows = []
    for nm, seq in (("실제 순서", seq_true), ("무작위 순서", seq_rand)):
        for d in (DISTS if nm == "실제 순서" else (1, 100)):
            rows.append({"순서": nm, **pair_stats(seq, X, P, E, L, d)})
    A = pd.DataFrame(rows)
    rnd = A[A["순서"] == "무작위 순서"].iloc[0]
    cols = ["Jaccard", "공유≥1", "leaf cos", "cat2 cos", "store cos", "임베딩 cos"]
    Ar = A.copy()
    for c in cols:
        Ar[c] = A[c] / rnd[c]
    log("== A) 거리별 인접 유저 유사도 (실제 값)\n" + A.round(4).to_string(index=False))
    log("== A') 무작위 순서 대비 배수 (1.0 = 순서 정보 없음)\n" + Ar[["순서", "d"] + cols].round(2).to_string(index=False))

    # B) 인접 유사도 수열의 자기상관
    lags = (1, 2, 3, 5, 10, 20)
    B = []
    for nm, seq in (("실제 순서", seq_true), ("무작위 순서", seq_rand)):
        a, b = seq[:-1], seq[1:]
        inter = np.asarray(X[a].multiply(X[b]).sum(1)).ravel()
        s_item = (inter > 0).astype(np.float64)
        s_leaf = np.asarray(P["leaf"][a].multiply(P["leaf"][b]).sum(1)).ravel()
        s_emb = np.sum(E[a] * E[b], 1)
        for sn, s in (("상품 공유", s_item), ("leaf cos", s_leaf), ("임베딩 cos", s_emb)):
            B.append({"순서": nm, "수열": sn, **{f"lag{k}": v for k, v in zip(lags, acf(s, lags))}})
    log("== B) 인접 유사도 수열의 자기상관 (연속 구간이 있으면 > 0)\n" + pd.DataFrame(B).round(4).to_string(index=False))

    # C) 연속 구간 길이
    C = []
    for nm, seq in (("실제 순서", seq_true), ("무작위 순서", seq_rand)):
        for k in (1, 3):
            linked = np.zeros(N_USERS - 1, bool)
            for j in range(1, k + 1):
                inter = np.asarray(X[seq[:-j]].multiply(X[seq[j:]]).sum(1)).ravel() > 0
                # p가 p+j와 공유하면 p..p+j 사이 연결을 모두 이음
                for t in range(j):
                    linked[t:t + len(inter)] |= inter
            rl = run_lengths(linked)
            C.append({"순서": nm, "다음 k명 안 공유로 연결": k, "구간 수": len(rl), "평균 길이": rl.mean(),
                      "중앙값": np.median(rl), "90%": np.percentile(rl, 90), "99%": np.percentile(rl, 99), "최대": rl.max(),
                      "10명 이상 구간에 속한 유저 비율": rl[rl >= 10].sum() / N_USERS})
    log("== C) 연속 구간 길이 (유저 수)\n" + pd.DataFrame(C).round(3).to_string(index=False))

    # D) 상품 중심 군집 지수
    pos_true = rank
    pos_rand = np.empty(N_USERS, np.int64)
    pos_rand[seq_rand] = np.arange(N_USERS)
    D = []
    for nm, pos in (("실제 순서", pos_true), ("무작위 순서", pos_rand)):
        ci, pop = cluster_index(X, pos, N_USERS)
        ok = ~np.isnan(ci)
        q = np.nanpercentile(ci, [10, 25, 50, 75, 90, 99])
        D.append({"순서": nm, "상품 수": int(ok.sum()), **{f"p{p}": v for p, v in zip([10, 25, 50, 75, 90, 99], q)},
                  "평균": float(np.nanmean(ci)), "인기도와 ρ": float(spearmanr(ci[ok], pop[ok])[0])})
        if nm == "실제 순서":
            pb = pd.cut(pd.Series(pop[ok]), [19, 49, 99, 199, 10**9], labels=["20-49", "50-99", "100-199", "200+"])
            byp = pd.Series(ci[ok]).groupby(pb.to_numpy(), observed=True).describe()[["count", "25%", "50%", "75%"]]
    log("== D) 상품별 구매자 위치 군집 지수 (1 = 무작위 수준, 클수록 특정 구간에 몰림)\n" + pd.DataFrame(D).round(3).to_string(index=False)
        + "\n  실제 순서, 인기도 구간별\n" + byp.round(3).to_string())

    # 상품별 군집 지수 저장 (fold 42·1·2, 그 fold 관측 이력만)
    for o in (42, 1, 2):
        tro, _ = split_per_user(train, seed=o)
        Xo = sp.csr_matrix((np.ones(len(tro), np.float32), (tro["user_id"], tro["item_id"])), shape=(N_USERS, N_ITEMS))
        Xo.data[:] = 1
        ci, _ = cluster_index(Xo, pos_true, N_USERS)
        ci_r, _ = cluster_index(Xo, pos_rand, N_USERS)
        np.savez(OUTPUT_DIR / f"sean237333_ordstruct_ci_o{o}.npz", ci=ci, ci_rand=ci_r)
    for nm, T in (("A", A), ("B", pd.DataFrame(B)), ("C", pd.DataFrame(C)), ("D", pd.DataFrame(D))):
        T.to_csv(OUTPUT_DIR / f"sean237333_ordstruct_{nm}.csv", index=False, encoding="utf-8-sig")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
