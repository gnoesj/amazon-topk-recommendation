"""실험 5-1 (최상윤) — Hard Negative 2단계 랭커 + 기존 랭커 혼합.

근거 (분석 1-1): 후보 안 정답의 순위 중앙값 약 70위, 21~200위에 정답 1,779개 (top-20 적중 1,157개보다 많음).
1단계 랭커가 상위로 올린 후보끼리(=어려운 음성 샘플)만 다시 학습해 상위권을 세밀하게 재정렬한다.

설계 (누수 방지)
- 1단계: A 유저로만 학습한 기준 랭커(outputs/sean237333_V6_xgb_raw_A, 시드 3개 평균) → B 유저 예측은 OOF.
- 2단계 데이터: B1 유저의 1단계 상위 N개 후보 그대로 (정답 강제 삽입 없음). top-N에 정답이 없는 유저도 평가에 포함.
- 2단계 학습·평가: B1 유저를 3등분해 교차 학습 (각 유저의 예측은 그 유저를 학습하지 않은 모델에서 나옴).
- 결합: 최종 점수 = (1−α)·(1단계 유저 안 순위 점수) + α·(2단계 유저 안 순위 점수), top-N 안에서만. B2는 사용하지 않음.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import ROUNDS, hits, setup, split_b, train_parts_frame, user_rank, xgb_models  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402

NS = (100, 200)
ALPHAS = (0.5, 1.0)
S2_SEEDS = (42, 43, 44)
S2_PARAMS = dict(objective="binary:logistic", eta=0.03, tree_method="hist", grow_policy="lossguide", max_leaves=31,
                 max_depth=0, min_child_weight=5, subsample=0.8, colsample_bytree=0.9, reg_lambda=10, max_bin=256,
                 verbosity=0)
S2_ROUNDS = 600


def rank_score(u, s):
    """유저 안 순위를 0~1 점수로 (1 = 1위). 서로 다른 랭커 점수를 같은 척도로 섞기 위함."""
    r = user_rank(u, s)
    n = pd.Series(u).map(pd.Series(u).value_counts()).to_numpy()
    return (1.0 - (r - 1) / np.maximum(n, 1)).astype(np.float32)


def main():
    R.KIND = "xgb"
    dev = "cuda" if gpu.cuda_ok() else "cpu"
    R.XGB_PARAMS["device"] = dev
    S2_PARAMS["device"] = dev
    t0 = time.time()
    A, gt, usB, den, parts, evalB = setup()
    B1, _ = split_b(usB)
    FB = R.load(evalB)
    FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
    feats = R.feats_of(FB.iloc[:5], "raw")
    F = train_parts_frame(parts, eval_users=usB)
    models = xgb_models(F, feats, "xgb_raw_A")
    del F
    FB["s1"] = np.mean([R.predict(m, FB, feats, ROUNDS) for m in models], axis=0).astype(np.float32)
    u_all = FB["user_id"].to_numpy()
    FB["r1"] = user_rank(u_all, FB["s1"].to_numpy())
    gt1 = {u: gt[u] for u in B1}
    den1 = np.array([min(len(gt1[u]), K) for u in B1], np.float64)
    h0 = hits(u_all, FB["item_id"].to_numpy(), FB["s1"].to_numpy(), gt1, B1)
    log(f"준비 {time.time() - t0:.0f}s | 1단계(기준점) B1 Recall@20 {h0.sum() / den1.sum():.5f}  (기록 0.07830)")

    fold_of = pd.Series(np.random.default_rng(7).integers(0, 3, len(B1)), index=B1)
    feats2 = feats + ["s1", "r1"]
    rows = []
    for N in NS:
        t = time.time()
        T = FB[FB["r1"] <= N].reset_index(drop=True)
        log(f"[N={N}] 2단계 데이터 {len(T):,}행, 정답 {int(T['y'].sum()):,}개 (B1 정답 {int(sum(len(v) for v in gt1.values())):,}개 중), "
            f"Recall@{N} 상한 {T['y'].sum() / den1.sum():.4f}")
        fu = fold_of.reindex(T["user_id"].to_numpy()).to_numpy()
        s2 = np.zeros(len(T), np.float32)
        for k in range(3):
            tr_m, te_m = fu != k, fu == k
            Tk = T[tr_m]
            Tk = Tk[Tk.groupby("user_id")["y"].transform("max") > 0]  # 정답이 top-N에 있는 유저만 학습 (평가는 전원)
            dtr = xgb.QuantileDMatrix(Tk[feats2], Tk["y"], max_bin=256)
            Xte = xgb.DMatrix(T.loc[te_m, feats2])
            s2[te_m] = np.mean([xgb.train({**S2_PARAMS, "seed": sd}, dtr, S2_ROUNDS).predict(Xte) for sd in S2_SEEDS], axis=0)
            del dtr, Xte, Tk
        u, i = T["user_id"].to_numpy(), T["item_id"].to_numpy()
        rs1, rs2 = rank_score(u, T["s1"].to_numpy()), rank_score(u, s2)
        for a in ALPHAS:
            h = hits(u, i, (1 - a) * rs1 + a * rs2, gt1, B1)
            log(f"  [N={N}, α={a}] B1 Recall@20 {h.sum() / den1.sum():.5f}  ({time.time() - t:.0f}s)")
            diff, lo, hi, pv = paired(f"N={N} α={a} − 기준점", h, h0, den1)
            rows.append({"N": N, "alpha": a, "recall_B1": h.sum() / den1.sum(), "diff": diff, "ci_lo": lo, "ci_hi": hi,
                         "p_le0": pv})
            np.save(OUTPUT_DIR / f"sean237333_hitsB1_exp5_N{N}_a{a}.npy", np.stack([B1, h, den1]))
        del T
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "sean237333_exp5_results.csv", index=False)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
