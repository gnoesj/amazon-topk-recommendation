"""로컬·LB 차이 진단 (19단계) — 담당: gnoesj (최재성)

v5는 로컬 +4.5%인데 LB +0.7%만 올랐다 (LB/local 1.07 → 1.03).
검증 B 유저와 test 유저에서 v4→v5 추천이 같은 방식으로 바뀌었는지 비교한다.
  1. v4 → v5 top-20 변화량 (몇 개가 바뀌었나)
  2. top-20 출신 구성 (RP3·EASE·순서 후보 vs BPR·LSA·st로 새로 들어온 후보)
  3. 유저당 후보 수
  4. 주요 feature 분포 (검증은 이력 90%, test는 100%로 만들어서 스케일이 다를 수 있음)
  5. 이력 길이 구간별 분해
  6. 추천 아이템 인기도
검증 쪽은 B 유저 적중을 출신별로 나눠 v5 이득이 어디서 왔는지도 본다.

    python scripts/gnoesj_diag_gap.py
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import gnoesj_ranker as R  # noqa: E402
from gnoesj_exp_harness import load_M, log  # noqa: E402
from gnoesj_features import FeatureBuilder  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

A3 = dict(num_leaves=31, min_child_samples=300, feature_fraction=0.9, lambda_l2=10.0)
SRC = {"rp3": ("s_rp3", 150), "ease": ("s_ease", 150), "ord": ("ord_w30", 30),
       "bpr": ("s_bpr", 50), "lsa": ("s_lsa", 50), "st": ("s_st", 50)}
FEATS = ["s_rp3", "s_ease", "s_bpr", "s_ials", "s_lsa", "s_st", "ord_w30", "ord_cnt30", "i_pop", "u_n"]
V4_TEST = "submissions/1114_2258_gnoesj_ranker_v4_f3_no-clip.csv"
train = load_train()
_, va = split_per_user(train, seed=SEED)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)


def val_preds(version, params):
    """gnoesj_ranker.py 검증 단계와 같은 방식: A 유저(fold 42·1·2)로 학습 → B 유저 예측."""
    R.VERSION = version
    p = {**R.PARAMS, **params}
    F = pd.read_pickle(OUTPUT_DIR / f"gnoesj_F_s42_c150_{version}.pkl")
    feats = [c for c in F.columns if c not in R.DROP and "clip" not in c.split("_")]
    is_a = np.isin(F["user_id"].to_numpy(), A)
    ex = []
    for s in (1, 2):
        E = pd.read_pickle(OUTPUT_DIR / f"gnoesj_F_s{s}_c150_{version}.pkl")
        ex.append(E[np.isin(E["user_id"].to_numpy(), A)])
        del E
    trA = pd.concat([R.with_pos(F[is_a])] + ex)
    del ex
    FB = F[~is_a].reset_index(drop=True)
    del F
    gc.collect()
    vB = R.with_pos(FB)
    m = lgb.train(p, lgb.Dataset(trA[feats], trA["y"]), 5000, valid_sets=[lgb.Dataset(vB[feats], vB["y"])],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    del trA, vB
    FB["pred"] = m.predict(FB[feats], num_iteration=m.best_iteration)
    log(f"{version} 검증 랭커 학습 완료 (best_it={m.best_iteration})")
    return FB


def add_src(F):
    """후보 집합 안 순위 = 전체 순위 (각 출처 top-N은 모두 후보에 들어 있으므로)."""
    g = F.groupby("user_id", sort=False)
    for k, (col, n) in SRC.items():
        F[f"in_{k}"] = (g[col].rank(ascending=False, method="first") <= n) & (F[col] > 0 if k == "ord" else True)
    F["old"] = F["in_rp3"] | F["in_ease"] | F["in_ord"]
    F["new_only"] = ~F["old"]
    return F


def top20(F):
    F = F.sort_values(["user_id", "pred"], ascending=[True, False])
    return F[F.groupby("user_id", sort=False).cumcount() < K]


def overlap(T, prev):
    """v5 top-20 중 v4 top-20에도 있던 비율 (유저 평균)."""
    keep = np.fromiter((i in prev.get(u, ()) for u, i in zip(T["user_id"].to_numpy(), T["item_id"].to_numpy())),
                       bool, len(T))
    return pd.Series(keep).groupby(T["user_id"].to_numpy()).mean()


def summarize(name, F, T, same):
    out = {"유저 수": F["user_id"].nunique(), "유저당 후보": len(F) / F["user_id"].nunique(),
           "후보 중 새 출신만": F["new_only"].mean(), "top20 중 새 출신만": T["new_only"].mean(),
           "top20 v4와 같은 비율": same.mean()}
    for k in SRC:
        out[f"top20 in_{k}"] = T[f"in_{k}"].mean()
    for c in FEATS:
        if c in T:
            out[f"top20 {c} 평균"] = T[c].mean()
            out[f"후보 {c} 중앙값"] = F[c].median()
    s = pd.Series(out, name=name)
    return s


def by_len(T, same, bins):
    un = T.groupby("user_id")["u_n"].first()
    b = pd.cut(un, bins)
    d = pd.DataFrame({"구간": b, "새출신": T.groupby("user_id")["new_only"].mean(), "v4와 같음": same})
    return d.groupby("구간", observed=True).agg(유저=("새출신", "size"), 새출신=("새출신", "mean"), v4와같음=("v4와 같음", "mean"))


def main():
    # ── 검증 B 유저 ──
    FB4 = val_preds("v4", {})
    prev_val = {u: set(g) for u, g in top20(FB4).groupby("user_id")["item_id"]}
    del FB4
    gc.collect()
    FB = add_src(val_preds("v5", A3))
    T = top20(FB)
    same_val = overlap(T, prev_val)
    gtB = {u: set(gt[u]) for u in T["user_id"].unique()}
    T = T.assign(hit=np.fromiter((i in gtB[u] for u, i in zip(T["user_id"].to_numpy(), T["item_id"].to_numpy())),
                                 bool, len(T)))
    den = sum(min(len(v), K) for v in gtB.values())
    hit4 = sum(len(prev_val.get(u, set()) & g) for u, g in gtB.items())
    log(f"[검증 B] v4 Recall {hit4 / den:.5f}  v5 Recall {T['hit'].sum() / den:.5f}")
    log(f"[검증 B] v5 적중 출신: 기존 후보 {T.loc[T['old'], 'hit'].sum() / den:.5f}  "
        f"새 출신만 {T.loc[T['new_only'], 'hit'].sum() / den:.5f}  "
        f"(새 출신 아이템 적중률 {T.loc[T['new_only'], 'hit'].mean():.4f} vs 기존 {T.loc[T['old'], 'hit'].mean():.4f})")
    bins = [0, 3, 5, 8, 12, 20, 40, 10 ** 6]
    sv = summarize("검증 B", FB, T, same_val)
    lv = by_len(T, same_val, bins)
    del FB
    gc.collect()

    # ── test 유저 ──
    cache = OUTPUT_DIR / "gnoesj_Ft_c150_v5.pkl"
    if cache.exists():
        Ft = pd.read_pickle(cache)
    else:
        log("test feature 생성 (v5, 전체 train)")
        cfg = R.VERSIONS["v5"]
        Ft = FeatureBuilder(train, load_M(), extra=cfg["extra"]).build(load_test_users(), n_cand=150,
                                                                      cand_extra=cfg["cand_extra"])
        pd.to_pickle(Ft, cache)
    P = pd.read_pickle(OUTPUT_DIR / "gnoesj_test_pred.pkl")  # v5 fold5 제출 (LB 0.07717) 예측값
    Ft = add_src(Ft.merge(P, on=["user_id", "item_id"], how="inner"))
    Tt = top20(Ft)
    sub4 = pd.read_csv(V4_TEST)
    prev_test = {int(u): set(map(int, s.split())) for u, s in zip(sub4["user_id"], sub4["item_id"])}
    same_test = overlap(Tt, prev_test)
    st = summarize("test", Ft, Tt, same_test)
    lt = by_len(Tt, same_test, bins)

    pd.set_option("display.width", 200)
    tab = pd.concat([sv, st], axis=1)
    tab["test/검증"] = tab["test"] / tab["검증 B"]
    log("검증 B vs test 비교:\n" + tab.round(4).to_string())
    log("이력 길이 구간별 (검증 B):\n" + lv.round(4).to_string())
    log("이력 길이 구간별 (test):\n" + lt.round(4).to_string())
    tab.to_csv(OUTPUT_DIR / "gnoesj_diag_gap.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
