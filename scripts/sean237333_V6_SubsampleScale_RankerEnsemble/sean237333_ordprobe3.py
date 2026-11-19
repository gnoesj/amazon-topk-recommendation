"""[순서 정보] 기존 feature를 통제한 추가 구분력 (층화 분석) (최상윤) — 모델 학습 없음.

교수님 공지 범위 안의 분석, 일반 방법론 개선과 따로 기록. 입력: sean237333_ordprobe2.py 캐시(B1 × fold 42·1·2 기존 후보 행,
V9 로컬 점수·순서 feature·FREEDOM·이웃 일관성·정답 표시)와 sean237333_ordstruct.py의 상품 군집 지수(그 fold 관측 이력).
이웃 정보는 그 fold 관측 이력(tr)만 사용, 정답은 평가에만 사용.

새 정보 후보:
  seg_cnt : 같은 '연속 구간'(다음 3명 안에 상품을 공유하면 이음, 관측 이력 기준) 안의 다른 유저 중 이 상품을 산 수
            — 고정 창(±30)과 달리 구간 경계를 넘지 않음. seg_len: 그 구간 길이
  ci      : 상품의 구매자 위치 군집 지수 (특정 구간에 몰리는 상품인지)
  coh3    : 유저의 ±3 이웃 중 관측 상품을 공유한 비율 (이웃 일관성)
  r_ord   : ord_w30의 유저 안 순위
통제: 층 = 이웃 수 구간(ord_cnt30: 0·1·2-3·4+) × 상품 인기도 구간 × FREEDOM 순위 구간 × V9 점수 구간(유저 안 순위 1-20·21-100·101+).
지표: 층마다 새 feature 상위 1/3 vs 하위 1/3의 정답 밀도 비 → 행 수 가중 평균 (1.0 = 추가 정보 없음),
      무작위 순서 대조(ci_rand, 순서를 섞어 만든 seg·coh)와 비교.

    python .../sean237333_ordprobe3.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gnoesj_features import load_block_rank, log  # noqa: E402
from sean237333_ordprobe2 import CACHE  # noqa: E402
from sean237333_ordstruct import run_lengths  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

LINK_K = 3


def segments(X, seq):
    """seq(위치 → 유저) 기준 연속 구간 id (위치별)."""
    linked = np.zeros(N_USERS - 1, bool)
    for j in range(1, LINK_K + 1):
        inter = np.asarray(X[seq[:-j]].multiply(X[seq[j:]]).sum(1)).ravel() > 0
        for t in range(j):
            linked[t:t + len(inter)] |= inter
    seg = np.r_[0, np.cumsum(~linked)]
    return seg, run_lengths(linked)


def seg_counts(X, seq, users, items_u, items_i):
    """후보 행(유저, 상품)마다 같은 구간 다른 유저 중 그 상품 구매 수, 구간 길이."""
    seg, _ = segments(X, seq)
    pos = np.empty(N_USERS, np.int64)
    pos[seq] = np.arange(N_USERS)
    useg = seg[pos]                                   # 유저 → 구간 id
    nseg = useg.max() + 1
    S = sp.csr_matrix((np.ones(N_USERS, np.float32), (useg, np.arange(N_USERS))), shape=(nseg, N_USERS)) @ X  # 구간 × 상품
    S = S.tocsr()
    seglen = np.bincount(useg, minlength=nseg)
    cnt = np.asarray(S[useg[items_u], items_i]).ravel() - np.asarray(X[items_u, items_i]).ravel()  # 자기 자신 제외 (후보는 안 본 상품이라 보통 0)
    return cnt.astype(np.float32), seglen[useg[items_u]].astype(np.float32)


def strat_lift(D, feat, strata):
    """층마다 feat 상위 1/3 vs 하위 1/3 정답 밀도 비, 행 수 가중 평균 (같은 값이 많으면 순위로 나눔)."""
    num = den = 0.0
    rows_hi = rows_lo = hit_hi = hit_lo = 0
    for _, g in D.groupby(strata, observed=True):
        if len(g) < 3000 or g["y"].sum() < 5:
            continue
        r = g[feat].rank(method="first") / len(g)
        hi, lo = r > 2 / 3, r <= 1 / 3
        if g.loc[hi, feat].min() == g.loc[lo, feat].max():   # 값 차이가 없는 층(모두 0 등)은 제외
            continue
        rows_hi += hi.sum(); rows_lo += lo.sum()
        hit_hi += g.loc[hi, "y"].sum(); hit_lo += g.loc[lo, "y"].sum()
        dh, dl = g.loc[hi, "y"].mean(), g.loc[lo, "y"].mean()
        if dl > 0:
            num += len(g) * dh / dl
            den += len(g)
    pooled = (hit_hi / max(rows_hi, 1)) / max(hit_lo / max(rows_lo, 1), 1e-12)
    return (num / den if den else np.nan), pooled, int(rows_hi + rows_lo)


def main() -> None:
    t0 = time.time()
    D, _, _ = pd.read_pickle(CACHE)
    keep = ["user_id", "item_id", "fold", "y", "v9", "ord_cnt30", "ord_w30", "fr_rank", "coh_share3", "r_ord_w30"]
    D = D[keep].copy()
    log(f"캐시 {len(D):,}행 ({time.time() - t0:.0f}s)")
    train = load_train()
    rank = load_block_rank()
    seq_true = np.argsort(rank)
    seq_rand = np.random.default_rng(0).permutation(N_USERS)
    D["seg_cnt"] = 0.0
    D["seg_len"] = 0.0
    D["seg_cnt_rand"] = 0.0
    D["ci"] = np.nan
    D["ci_rand"] = np.nan
    D["pop"] = 0.0
    for o in (42, 1, 2):
        m = (D["fold"] == o).to_numpy()
        tr, _ = split_per_user(train, seed=o)
        X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"], tr["item_id"])), shape=(N_USERS, N_ITEMS))
        X.data[:] = 1
        X = X.tocsr()
        u, i = D.loc[m, "user_id"].to_numpy(), D.loc[m, "item_id"].to_numpy()
        c, sl = seg_counts(X, seq_true, None, u, i)
        cr, _ = seg_counts(X, seq_rand, None, u, i)
        D.loc[m, "seg_cnt"], D.loc[m, "seg_len"], D.loc[m, "seg_cnt_rand"] = c, sl, cr
        z = np.load(OUTPUT_DIR / f"sean237333_ordstruct_ci_o{o}.npz")
        D.loc[m, "ci"], D.loc[m, "ci_rand"] = z["ci"][i], z["ci_rand"][i]
        D.loc[m, "pop"] = np.asarray(X.sum(0)).ravel()[i]
        log(f"  fold {o} 구간 feature ({time.time() - t0:.0f}s)")
    D["ci"] = D["ci"].fillna(-1)
    D["ci_rand"] = D["ci_rand"].fillna(-1)
    D["v9_rank"] = D.groupby(["fold", "user_id"])["v9"].rank(ascending=False, method="first")
    D["b_ord"] = pd.cut(D["ord_cnt30"], [-1, 0, 1, 3, 10**6], labels=["0", "1", "2-3", "4+"])
    D["b_pop"] = pd.cut(D["pop"], [0, 19, 49, 99, 10**9], labels=["5-19", "20-49", "50-99", "100+"])
    D["b_fr"] = pd.cut(D["fr_rank"], [0, 50, 300, 10**6], labels=["1-50", "51-300", "301+"])
    D["b_v9"] = pd.cut(D["v9_rank"], [0, 20, 100, 10**6], labels=["1-20", "21-100", "101+"])
    strata = ["fold", "b_ord", "b_pop", "b_fr", "b_v9"]

    rows = []
    for feat, ctrl in (("seg_cnt", "seg_cnt_rand"), ("seg_len", None), ("ci", "ci_rand"), ("coh_share3", None), ("r_ord_w30", None)):
        f = feat if feat != "r_ord_w30" else "neg_r_ord"
        if feat == "r_ord_w30":
            D["neg_r_ord"] = -D["r_ord_w30"]
        lift, pooled, n = strat_lift(D, f, strata)
        rows.append({"feature": feat, "순서": "실제", "층별 밀도비(가중 평균)": lift, "합산 밀도비": pooled, "비교 행 수": n})
        if ctrl:
            lift, pooled, n = strat_lift(D, ctrl, strata)
            rows.append({"feature": feat, "순서": "무작위 대조", "층별 밀도비(가중 평균)": lift, "합산 밀도비": pooled, "비교 행 수": n})
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    log("== 기존 feature(이웃 수·인기도·FREEDOM 순위·V9 순위)를 통제한 추가 구분력: 상위 1/3 vs 하위 1/3 정답 밀도 비 (1.0 = 추가 정보 없음)\n"
        + T.round(3).to_string(index=False))
    # 이웃 수가 같은 후보에서 같은 구간 이웃 수별 밀도 (참고)
    sub = D[D["ord_cnt30"].between(1, 3)]
    g = sub.groupby([sub["ord_cnt30"].astype(int), pd.cut(sub["seg_cnt"], [-1, 0, 1, 10**6], labels=["0", "1", "2+"])], observed=True)["y"].agg(["sum", "count"])
    g["밀도‰"] = g["sum"] / g["count"] * 1000
    log("== 참고: 이웃 수(±30) 1~3인 후보에서 같은 구간 이웃 수별 정답 밀도\n" + g.round(3).to_string())
    T.to_csv(OUTPUT_DIR / "sean237333_ordprobe3.csv", index=False, encoding="utf-8-sig")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
