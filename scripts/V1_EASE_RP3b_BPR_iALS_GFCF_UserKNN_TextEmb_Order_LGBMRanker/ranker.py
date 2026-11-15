"""2단계 랭커 v6: 후보 구성 비교 → 학습 → 제출 — 담당: kwonyeonghun (권영훈)

gnoesj(최재성)의 랭커(scripts/gnoesj_ranker.py)와 같은 검증 방식을 씁니다.
  - val 유저를 반반(A/B) 나눠 A로 LightGBM 학습, B에서 Recall@20 측정 (같은 난수 → 같은 A/B)
  - 구성 간 비교는 같은 B 유저의 유저 단위 paired bootstrap (2,000회)
fold는 scripts/features.py로 미리 만들어 둡니다 (후보 출처 비트마스크 src 포함).

    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ranker.py --diag                                   # 출처별 후보 상한만
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ranker.py --configs v5eq v6 --extra-seeds 1 2 --no-submit
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ranker.py --configs v6 --extra-seeds 1 2           # 제출 파일까지
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))  # 최재성(gnoesj) 기반 코드 사본
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 이 폴더 (ease.py, features.py)

import gpu  # noqa: E402
import lightgbm as lgb  # noqa: E402
from gnoesj_features import log  # noqa: E402
from features import (BIT, RANK_COLS, RANK_COLS_NEW, SOURCES, V5_SOURCES, add_rank_features,  # noqa: E402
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
# GPU 랭커: LightGBM 배포판에는 GPU 기능이 없어 XGBoost(CUDA)를 씀. 위 설정에 대응하는 값
# (min_child_weight 0.5 ≈ 정답 비율 0.2%에서 min_child_samples 300의 헤시안 합)
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="auc", eta=0.03, tree_method="hist", device="cuda",
                  grow_policy="lossguide", max_leaves=31, max_depth=0, min_child_weight=0.5, subsample=0.8,
                  colsample_bytree=0.9, reg_lambda=10, max_bin=256, verbosity=0, seed=42)


def make_data(kind, F, feats, ref=None):
    if kind == "xgb":
        import xgboost as xgb

        return xgb.QuantileDMatrix(F[feats], F["y"], ref=ref, max_bin=XGB_PARAMS["max_bin"])
    return lgb.Dataset(F[feats], F["y"], reference=ref, free_raw_data=False)


def fit_booster(kind, dtrain, rounds, seed=42, dvalid=None, early=150):
    """반환: (모델, 사용할 트리 수). dvalid가 있으면 early stopping."""
    if kind == "xgb":
        import xgboost as xgb

        params = {**XGB_PARAMS, "seed": seed}
        if dvalid is None:
            return xgb.train(params, dtrain, rounds), rounds
        m = xgb.train(params, dtrain, rounds, evals=[(dvalid, "val")], early_stopping_rounds=early,
                      verbose_eval=False)
        return m, m.best_iteration + 1
    params = {**PARAMS, "seed": seed}
    if dvalid is None:
        return lgb.train(params, dtrain, num_boost_round=rounds), rounds
    m = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=[dvalid],
                  callbacks=[lgb.early_stopping(early, verbose=False)])
    return m, m.best_iteration


def _predict_one(m, X, num_iteration=None):
    if isinstance(m, lgb.Booster):
        return m.predict(X, num_iteration=num_iteration)
    import xgboost as xgb

    return m.predict(xgb.DMatrix(X), iteration_range=(0, num_iteration or 0))


def importance(m, feats):
    if isinstance(m, lgb.Booster):
        return pd.Series(m.feature_importance("gain"), index=feats, dtype=float)
    return pd.Series(m.get_score(importance_type="total_gain")).reindex(feats).fillna(0.0)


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


def predict(models, F, feats, num_iteration=None, chunk=2_000_000):
    """메모리를 아끼기 위해 나눠서 예측. 모델이 여러 개면 평균."""
    models = models if isinstance(models, list) else [models]
    out = np.zeros(len(F), np.float64)
    for s in range(0, len(F), chunk):
        X = F.iloc[s:s + chunk][feats]
        for m in models:
            out[s:s + chunk] += _predict_one(m, X, num_iteration)
    return out / len(models)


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
    ap.add_argument("--booster", default="auto", choices=["auto", "xgb", "lgb"],
                    help="auto: GPU가 있으면 XGBoost(GPU), 없으면 LightGBM(CPU)")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()
    PARAMS["learning_rate"] = XGB_PARAMS["eta"] = args.lr
    kind = args.booster if args.booster != "auto" else ("xgb" if gpu.cuda_ok() else "lgb")
    XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    if not args.diag:
        log("랭커: " + ("XGBoost (" + XGB_PARAMS["device"] + ")" if kind == "xgb" else "LightGBM (cpu)"))
    if args.sources is not None:
        CONFIGS["custom"] = dict(sources=V5_SOURCES + args.sources, new=True)

    train = load_train()
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    if args.diag:
        diag(pd.read_pickle(fold_path(SEED)), gt)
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
        F = select(pd.read_pickle(fold_path(SEED)), cfg)  # 큰 fold는 구성마다 다시 읽어 메모리를 아낌
        feats = feature_list(F, cfg)
        is_a = np.isin(F["user_id"].to_numpy(), A)
        extras = [select(E[np.isin(E["user_id"].to_numpy(), A)], cfg) for E in extras0]
        trainA = pd.concat([with_pos(F[is_a])] + [with_pos(E) for E in extras])
        FB = F[~is_a].copy()
        validB = with_pos(FB)
        ceil = FB["y"].sum() / den.sum()
        log(f"[{name}] 후보 유저당 {len(F) / len(users):.0f}개, B 상한 {ceil:.4f}, feature {len(feats)}개, "
            f"학습 {len(trainA):,}행 (정답 {int(trainA['y'].sum()):,}개, fold {1 + len(extras)}개)")
        dtrain = make_data(kind, trainA, feats)
        model, best_it = fit_booster(kind, dtrain, args.rounds, dvalid=make_data(kind, validB, feats, ref=dtrain))
        del dtrain
        FB["pred"] = predict(model, FB, feats, best_it)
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
        imp = importance(model, feats).sort_values(ascending=False)
        log(f"[{name}] 중요도 상위 12: " + ", ".join(f"{k} {v:.3f}" for k, v in (imp / imp.sum()).head(12).items()))
        suffix = "_xgb" if kind == "xgb" else ""
        np.save(OUTPUT_DIR / f"kwonyeonghun_hitsB_{name}{suffix}.npy", np.stack([usB, hits, den]))
        ref_file = OUTPUT_DIR / f"kwonyeonghun_hitsB_{name}.npy"
        if kind == "xgb" and ref_file.exists():  # 같은 구성의 LightGBM(CPU) 결과와 같은 유저로 비교
            d = hits - np.load(ref_file)[1]
            idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
            boots = d[idx].sum(1) / den[idx].sum(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            log(f"[{name}] XGBoost(GPU) − LightGBM(CPU): {d.sum() / den.sum():+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]")
        if best is None or r > results[best]["recall"]:
            best = name
        del F, FB, trainA, validB, extras, model

    if args.no_submit:
        return

    # ───────── 제출: 가장 좋은 구성으로 모든 fold·모든 유저 재학습 → 전체 train 후보에 적용 ─────────
    cfg, feats = CONFIGS[best], results[best]["feats"]
    rounds = int(results[best]["best_it"] * 1.1)
    log(f"제출 구성 = {best}, {rounds} rounds, 시드 {args.n_models}개 평균")
    full = pd.concat([with_pos(select(pd.read_pickle(fold_path(SEED)), cfg))]
                     + [with_pos(select(E, cfg)) for E in extras0])
    del extras0
    dfull = make_data(kind, full, feats)
    del full
    models = [fit_booster(kind, dfull, rounds, seed=42 + s)[0] for s in range(args.n_models)]
    del dfull
    Ft = select(pd.read_pickle(fold_path(None)), cfg)
    Ft["pred"] = predict(models, Ft, feats)
    pd.to_pickle(Ft[["user_id", "item_id", "pred"]], OUTPUT_DIR / f"kwonyeonghun_test_pred_{best}.pkl")
    test_users = load_test_users()
    save_submission(top_k(Ft, "pred"), test_users, f"kwonyeonghun_ranker_{best}_f{1 + len(args.extra_seeds)}" + ("_gpu" if kind == "xgb" else ""),
                    seen=user_item_sets(train))


if __name__ == "__main__":
    main()
