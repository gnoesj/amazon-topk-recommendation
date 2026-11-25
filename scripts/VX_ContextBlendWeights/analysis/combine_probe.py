"""[V10 사전 확인] 세 랭커를 '상황에 따라 다르게' 섞으면 고정 비중보다 오르는가 — 담당: kwonyeonghun (권영훈)

V9의 리더보드 상승은 fold 수보다 혼합 비중 재조정에서 나왔다. 지금은 모든 유저·상품에 같은 비중을 쓴다.
fold 42 B 유저의 V9 로컬 예측(pred9.npz)으로, B 유저를 반으로 나눠 한쪽에서 고르고/학습하고 다른 쪽에서 평가 (교차):
  1) 고정 비중 (기준): 격자에서 한 쌍
  2) 유저 이력 길이 구간별 비중
  3) 작은 결합 모델: 각 유저 상위 100개 후보에서, 세 랭커의 로짓·유저 안 순위 + 이력 길이·상품 인기도로 정답 확률을 다시 학습
3)이 고정 비중보다 분명히 오르면 2단계 결합(스태킹)을 만들 가치가 있다.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

GRID = list(itertools.product([0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.1, 0.2, 0.3, 0.4, 0.5]))
TOP = 100


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def within_rank(u, s):
    o = np.lexsort((-s, u))
    first = np.r_[0, np.flatnonzero(u[o][1:] != u[o][:-1]) + 1]
    r = np.empty(len(o), np.int64)
    r[o] = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    return r


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    pos_of = {x: k for k, x in enumerate(usB)}
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    p9 = dict(np.load(OUTPUT_DIR / "V9_local" / "pred9.npz"))
    y = np.isin(u.astype(np.int64) * 100000 + i, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    un = tr.groupby("user_id").size().reindex(range(int(u.max()) + 1), fill_value=0).to_numpy()
    ipop = np.bincount(tr["item_id"], minlength=N_ITEMS)

    # 상위 TOP 후보만 남김 (기준 혼합 순위). 재조정으로 101위 이하가 20위 안에 드는 경우는 무시할 만함
    base = MF.blend(p9, 0.4, 0.3)
    keep = within_rank(u, base) < TOP
    u, i, y = u[keep], i[keep], y[keep]
    P = {k: v[keep].astype(np.float64) for k, v in p9.items()}
    log(f"상위 {TOP}개 후보 {keep.sum():,}행 (정답 {y.sum():,} / 전체 B 유저 정답 분모 {den.sum():,.0f})")

    def hits(pred, uu=u, ii=i, yy=y):
        o = np.lexsort((-pred, uu))
        first = np.r_[0, np.flatnonzero(uu[o][1:] != uu[o][:-1]) + 1]
        r = np.empty(len(o), np.int64)
        r[o] = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
        h = np.zeros(len(usB))
        np.add.at(h, np.array([pos_of[x] for x in uu[(r < K) & yy]], np.int64), 1)
        return h

    half = np.random.default_rng(7).random(len(usB)) < 0.5  # 유저 절반 (교차)
    H = {g: hits(MF.blend(P, *g)) for g in GRID}

    def cv_fixed():
        out, ch = np.zeros(len(usB)), []
        for h in (half, ~half):
            g = max(GRID, key=lambda g: H[g][h].sum())
            ch.append(g)
            out[~h] = H[g][~h]
        return out, ch

    h_fix, ch = cv_fixed()
    log(f"== 1) 고정 비중 (교차 선택 {ch}): {h_fix.sum() / den.sum():.5f}")

    # 2) 유저 이력 길이 구간별 비중
    ub = un[usB]
    seg = np.digitize(ub, [12, 16, 26])  # ≤11, 12~15, 16~25, 26+
    h_seg = np.zeros(len(usB))
    for h in (half, ~half):
        for sg in range(4):
            m_tr, m_te = h & (seg == sg), ~h & (seg == sg)
            g = max(GRID, key=lambda g: H[g][m_tr].sum())
            h_seg[m_te] = H[g][m_te]
    log(f"== 2) 이력 길이 구간별 비중: {h_seg.sum() / den.sum():.5f}")
    R.paired("구간별 비중 − 고정 비중", h_seg, h_fix, den)

    # 3) 작은 결합 모델
    import xgboost as xgb

    names = ["lg_xgb", "lg_cat", "lg_mlp", "r_xgb", "r_cat", "r_mlp", "log_un", "log_ipop"]
    X = np.column_stack([logit(P["xgb"]), logit(P["cat"]), logit(P["mlp"]),
                         within_rank(u, P["xgb"]), within_rank(u, P["cat"]), within_rank(u, P["mlp"]),
                         np.log1p(un[u]), np.log1p(ipop[i])]).astype(np.float32)
    uh = half[np.array([pos_of[x] for x in u])]
    pred = np.zeros(len(u))
    for h in (True, False):
        trn, tst = np.flatnonzero(uh == h), np.flatnonzero(uh != h)
        tu = np.unique(u[trn])
        vs = np.isin(u[trn], np.random.default_rng(3).choice(tu, len(tu) // 5, replace=False))
        dtr = xgb.DMatrix(X[trn[~vs]], y[trn[~vs]], feature_names=names)
        dva = xgb.DMatrix(X[trn[vs]], y[trn[vs]], feature_names=names)
        p = dict(objective="binary:logistic", eval_metric="auc", eta=0.05, max_depth=4, min_child_weight=5,
                 subsample=0.8, colsample_bytree=1.0, reg_lambda=10, tree_method="hist", device="cuda", seed=0, verbosity=0)
        m = xgb.train(p, dtr, 2000, evals=[(dva, "val")], early_stopping_rounds=100, verbose_eval=False)
        pred[tst] = m.predict(xgb.DMatrix(X[tst], feature_names=names), iteration_range=(0, m.best_iteration + 1))
        imp = m.get_score(importance_type="gain")
        log(f"  결합 모델 (학습 유저 절반, 트리 {m.best_iteration + 1}) 중요도: "
            + ", ".join(f"{k} {v / sum(imp.values()):.2f}" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])))
    h_stk = hits(pred)
    log(f"== 3) 결합 모델: {h_stk.sum() / den.sum():.5f}")
    R.paired("결합 모델 − 고정 비중", h_stk, h_fix, den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
