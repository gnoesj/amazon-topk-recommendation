"""2단계 랭커 v6: 후보 구성 비교 → 학습 → 제출 — 담당: kwonyeonghun (권영훈)

gnoesj(최재성)의 랭커(scripts/gnoesj_ranker.py)와 같은 검증 방식을 씁니다.
  - val 유저를 반반(A/B) 나눠 A로 LightGBM 학습, B에서 Recall@20 측정 (같은 난수 → 같은 A/B)
  - 구성 간 비교는 같은 B 유저의 유저 단위 paired bootstrap (2,000회)
fold는 scripts/kwonyeonghun_v6_features.py로 미리 만들어 둡니다 (후보 출처 비트마스크 src 포함).

    python scripts/kwonyeonghun_v6_ranker.py --diag                                   # 출처별 후보 상한만
    python scripts/kwonyeonghun_v6_ranker.py --configs v5eq v6 --extra-seeds 1 2 --no-submit
    python scripts/kwonyeonghun_v6_ranker.py --configs v6 --extra-seeds 1 2           # 제출 파일까지
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
from gnoesj_features import log  # noqa: E402
from kwonyeonghun_v6_features import (BIT, RANK_COLS, RANK_COLS_NEW, SOURCES, V5_SOURCES, add_rank_features,  # noqa: E402
                                      fold_path, src_mask)

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

NEW_FEATS = {"s_gfcf", "s_uknn", "r_gfcf", "z_gfcf", "r_uknn", "z_uknn"}
DROP = {"user_id", "item_id", "y", "pred", "src"}
ALL_SOURCES = [name for name, *_ in SOURCES]
CONFIGS = {
    "v5eq": dict(sources=V5_SOURCES, new=False),   # 최재성 v5와 같은 후보·feature (이 환경에서 재현)
    "v5feat": dict(sources=V5_SOURCES, new=True),  # v5 후보 + 새 모델 feature
    "v6cand": dict(sources=ALL_SOURCES, new=False),  # 후보만 확대
    "v6": dict(sources=ALL_SOURCES, new=True),     # 후보 확대 + 새 모델 feature
}
# 최재성 16단계에서 고른 설정 (leaves 31, min_child 300, ff 0.9, L2 10)
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=31, min_child_samples=300,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, seed=42,
              num_threads=12)


def with_pos(F):
    return F[F.groupby("user_id")["y"].transform("max") > 0]


def select(F, cfg):
    """구성에 맞는 후보만 남기고, 그 후보 집합 안에서 순위 feature를 계산."""
    sub = F[(F["src"].to_numpy() & src_mask(cfg["sources"])) != 0].reset_index(drop=True)
    return add_rank_features(sub, RANK_COLS + (RANK_COLS_NEW if cfg["new"] else []))


def feature_list(F, cfg):
    return [c for c in F.columns if c not in DROP and (cfg["new"] or c not in NEW_FEATS)]


def top_k(F, col, k=K):
    o = np.lexsort((-F[col].to_numpy(), F["user_id"].to_numpy()))
    u, i = F["user_id"].to_numpy()[o], F["item_id"].to_numpy()[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    return {int(u[a]): i[a:a + k][u[a:a + k] == u[a]].tolist() for a in first}


def diag(F, gt):
    denom = sum(min(len(g), K) for g in gt.values())
    n_users = F["user_id"].nunique()
    src, y = F["src"].to_numpy(), F["y"].to_numpy()
    base = (src & src_mask(V5_SOURCES)) != 0
    log(f"v5 후보: 유저당 {base.sum() / n_users:.0f}개, 상한 {y[base].sum() / denom:.4f}  |  "
        f"전체 출처: 유저당 {len(F) / n_users:.0f}개, 상한 {y.sum() / denom:.4f}")
    log("v5 후보에 출처 하나를 더했을 때 (새 후보 수/유저, 상한 증가, 새 후보의 정답 비율):")
    for name in ALL_SOURCES:
        if name in V5_SOURCES:
            continue
        new = ((src & BIT[name]) != 0) & ~base
        log(f"  + {name:9s} 새 후보 {new.sum() / n_users:5.1f}  상한 +{y[new].sum() / denom:.4f}  "
            f"정답 비율 {y[new].mean() * 100:.3f}%")
    log(f"  (참고) v5 후보의 정답 비율 {y[base].mean() * 100:.3f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["v5eq", "v6"])
    ap.add_argument("--sources", nargs="*", default=None, help="'custom' 구성의 후보 출처 (v5 출처에 추가할 것들)")
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[])
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--rounds", type=int, default=6000)
    ap.add_argument("--n-models", type=int, default=3)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()
    PARAMS["learning_rate"] = args.lr
    if args.sources is not None:
        CONFIGS["custom"] = dict(sources=V5_SOURCES + args.sources, new=True)

    train = load_train()
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    F0 = pd.read_pickle(fold_path(SEED))
    if args.diag:
        diag(F0, gt)
        return
    extras0 = [pd.read_pickle(fold_path(s)) for s in args.extra_seeds]
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)  # gnoesj_ranker와 같은 A/B
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)

    results, best = {}, None
    for name in args.configs:
        cfg = CONFIGS[name]
        t = time.time()
        F = select(F0, cfg)
        feats = feature_list(F, cfg)
        is_a = np.isin(F["user_id"].to_numpy(), A)
        extras = [select(E[np.isin(E["user_id"].to_numpy(), A)], cfg) for E in extras0]
        trainA = pd.concat([with_pos(F[is_a])] + [with_pos(E) for E in extras])
        FB = F[~is_a]
        validB = with_pos(FB)
        ceil = FB["y"].sum() / den.sum()
        log(f"[{name}] 후보 유저당 {len(F) / len(users):.0f}개, B 상한 {ceil:.4f}, feature {len(feats)}개, "
            f"학습 {len(trainA):,}행 (정답 {int(trainA['y'].sum()):,}개, fold {1 + len(extras)}개)")
        model = lgb.train(PARAMS, lgb.Dataset(trainA[feats], trainA["y"]), num_boost_round=args.rounds,
                          valid_sets=[lgb.Dataset(validB[feats], validB["y"])],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
        best_it = model.best_iteration
        FB = FB.assign(pred=model.predict(FB[feats], num_iteration=best_it))
        rec = top_k(FB, "pred")
        hits = np.array([len(set(rec.get(int(u), [])) & gt[u]) for u in usB], np.float64)
        r = hits.sum() / den.sum()
        results[name] = dict(recall=r, hits=hits, best_it=best_it, feats=feats)
        msg = f"[{name}] Recall@20 (B 유저 {len(usB):,}명) = {r:.5f}  best_it={best_it}  ({time.time() - t:.0f}s)"
        base = results[args.configs[0]]
        if name != args.configs[0]:
            d = hits - base["hits"]
            idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
            boots = d[idx].sum(1) / den[idx].sum(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            msg += (f"\n      paired vs {args.configs[0]}: {d.sum() / den.sum():+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]  "
                    f"P(차이≤0)={(boots <= 0).mean():.3f}")
        log(msg)
        imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
        log(f"[{name}] 중요도 상위 12: " + ", ".join(f"{k} {v:.3f}" for k, v in (imp / imp.sum()).head(12).items()))
        np.save(OUTPUT_DIR / f"kwonyeonghun_hitsB_{name}.npy", np.stack([usB, hits, den]))
        if best is None or r > results[best]["recall"]:
            best = name
        del F, FB, trainA, validB, extras, model

    if args.no_submit:
        return

    # ───────── 제출: 가장 좋은 구성으로 모든 fold·모든 유저 재학습 → 전체 train 후보에 적용 ─────────
    cfg, feats = CONFIGS[best], results[best]["feats"]
    rounds = int(results[best]["best_it"] * 1.1)
    log(f"제출 구성 = {best}, {rounds} rounds, 시드 {args.n_models}개 평균")
    full = pd.concat([with_pos(select(F0, cfg))] + [with_pos(select(E, cfg)) for E in extras0])
    del F0, extras0
    dfull = lgb.Dataset(full[feats], full["y"], free_raw_data=False)
    models = [lgb.train({**PARAMS, "seed": 42 + s}, dfull, num_boost_round=rounds) for s in range(args.n_models)]
    del full, dfull
    Ft = select(pd.read_pickle(fold_path(None)), cfg)
    Ft["pred"] = np.mean([m.predict(Ft[feats]) for m in models], axis=0)
    pd.to_pickle(Ft[["user_id", "item_id", "pred"]], OUTPUT_DIR / f"kwonyeonghun_test_pred_{best}.pkl")
    test_users = load_test_users()
    save_submission(top_k(Ft, "pred"), test_users, f"kwonyeonghun_ranker_{best}_f{1 + len(args.extra_seeds)}",
                    seen=user_item_sets(train))


if __name__ == "__main__":
    main()
