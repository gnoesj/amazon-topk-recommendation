"""실험: test-time 서브샘플링 (22단계) — 담당: gnoesj (최재성)

21단계 분위 매핑은 feature를 하나씩 맞춰서 검증·test 차이의 1/3만 좁혔다 (LB 0.07725 → 0.07831).
더 근본적인 방법: test feature도 학습과 똑같이 "이력 90%"로 만든다.
  - 분할 시드 s의 tr(유저별 90%)로 FeatureBuilder → test 유저 후보·feature (fold 캐시와 같은 조건)
  - 빠진 10%(전체 train에서는 이미 본 아이템)는 후보에서 제거
  - 시드 42·1·2 세 가지 90% 샘플로 예측해 확률 평균 (후보에 없으면 0) → 버린 10% 정보를 서로 보완
제출 파일 2개: (a) 서브샘플 3개 평균, (b) (a) + 21단계 분위 매핑 예측 평균
학습은 v5와 같다 (A3, 1383 rounds, 시드 3개). 모델은 outputs/gnoesj_v5_model_s*.txt 로 저장해 재사용.

    python scripts/gnoesj_exp_tta.py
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
from gnoesj_diag_gap import SRC, add_src, top20  # noqa: E402
from gnoesj_exp_harness import load_M, log, record, train  # noqa: E402
from gnoesj_exp_scale import A3, BEST_IT, qmap  # noqa: E402
from gnoesj_features import FeatureBuilder  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, user_item_sets  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

SUB_SEEDS = (42, 1, 2)


def models_and_feats():
    F42 = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v5.pkl")
    feats = [c for c in F42.columns if c not in R.DROP and "clip" not in c.split("_")]
    paths = [OUTPUT_DIR / f"gnoesj_v5_model_s{k}.txt" for k in range(3)]
    if all(p.exists() for p in paths):
        del F42
        # LightGBM C 라이브러리는 한글 경로에 직접 읽고 쓰지 못해서 문자열로 주고받는다
        return [lgb.Booster(model_str=p.read_text(encoding="utf-8")) for p in paths], feats, None
    mapped = [c for c in feats if not c.startswith(("r_", "z_"))]
    sample = np.random.default_rng(0).choice(len(F42), min(3_000_000, len(F42)), replace=False)
    ref = {c: np.sort(F42[c].to_numpy()[sample]) for c in mapped}
    full = pd.concat([R.with_pos(F42)] + [pd.read_pickle(OUTPUT_DIR / f"gnoesj_F_s{s}_c150_v5.pkl") for s in (1, 2)])
    del F42
    gc.collect()
    ds = lgb.Dataset(full[feats], full["y"]).construct()
    del full
    gc.collect()
    log(f"제출용 재학습: v5 + A3, {int(BEST_IT * 1.1)} rounds, 시드 3개")
    ms = []
    for k, p in enumerate(paths):
        m = lgb.train({**R.PARAMS, **A3, "seed": 42 + k}, ds, int(BEST_IT * 1.1))
        p.write_text(m.model_to_string(), encoding="utf-8")
        ms.append(m)
    return ms, feats, ref


def predict(ms, X):
    return np.mean([m.predict(X) for m in ms], axis=0).astype(np.float32)


def share(F, label):
    T = top20(add_src(F.copy()))
    v = float(T["new_only"].mean())
    log(f"[{label}] test top-20 중 새 출신 {v:.4f} (검증 B 0.1298)  "
        + "  ".join(f"in_{k}={T[f'in_{k}'].mean():.3f}" for k in SRC))
    record(name=f"[TTA] {label} test top20 새 출신 비율", value=round(v, 4))


def main():
    ms, feats, ref = models_and_feats()
    test_users = load_test_users()
    seen_full = set((train["user_id"].to_numpy(np.int64) * N_ITEMS + train["item_id"].to_numpy()).tolist())
    M = None
    preds = []
    for s in SUB_SEEDS:
        cache = OUTPUT_DIR / f"gnoesj_Ftta_s{s}_v5.pkl"
        if cache.exists():
            F = pd.read_pickle(cache)
        else:
            log(f"서브샘플 {s}: FeatureBuilder (이력 90%)")
            M = M or load_M()
            tr, _ = split_per_user(train, seed=s)
            cfg = R.VERSIONS["v5"]
            F = FeatureBuilder(tr, M, extra=cfg["extra"]).build(test_users, n_cand=150, cand_extra=cfg["cand_extra"])
            pd.to_pickle(F, cache)
        key = F["user_id"].to_numpy(np.int64) * N_ITEMS + F["item_id"].to_numpy()
        F = F[~np.fromiter((k in seen_full for k in key.tolist()), bool, len(key))].reset_index(drop=True)
        F["pred"] = predict(ms, F[feats])
        share(F, f"서브샘플 {s}")
        preds.append(F[["user_id", "item_id", "pred"]].copy())
        del F
        gc.collect()

    # (a) 서브샘플 평균: 후보에 없던 쪽은 확률 0
    P = pd.concat(preds).groupby(["user_id", "item_id"], as_index=False)["pred"].sum()
    P["pred"] /= len(SUB_SEEDS)
    del preds
    Ft = pd.read_pickle(OUTPUT_DIR / "gnoesj_Ft_c150_v5.pkl")
    share(Ft.drop(columns=[c for c in Ft.columns if c.startswith("pred")], errors="ignore")
          .merge(P, on=["user_id", "item_id"], how="inner"), "서브샘플 3개 평균 (전체 후보와 겹치는 부분)")
    path_a = save_submission(R.top_k(P, "pred"), test_users, "gnoesj_exp_tta3_v5", seen=user_item_sets(train))
    record(name="[제출 파일] gnoesj_exp_tta3_v5", path=str(path_a))

    # (b) + 분위 매핑 예측 (21단계)
    if ref is None:
        F42 = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v5.pkl")
        mapped = [c for c in feats if not c.startswith(("r_", "z_"))]
        sample = np.random.default_rng(0).choice(len(F42), min(3_000_000, len(F42)), replace=False)
        ref = {c: np.sort(F42[c].to_numpy()[sample]) for c in mapped}
        del F42
    X = Ft[feats].copy()
    for c, r in ref.items():
        X[c] = qmap(X[c].to_numpy(), r)
    Q = Ft[["user_id", "item_id"]].assign(pred=predict(ms, X))
    del X, Ft
    gc.collect()
    B = P.merge(Q, on=["user_id", "item_id"], how="outer", suffixes=("_a", "_q")).fillna(0.0)
    B["pred"] = (B["pred_a"] + B["pred_q"]) / 2
    path_b = save_submission(R.top_k(B, "pred"), test_users, "gnoesj_exp_tta3qmap_v5", seen=user_item_sets(train))
    record(name="[제출 파일] gnoesj_exp_tta3qmap_v5", path=str(path_b))


if __name__ == "__main__":
    main()
