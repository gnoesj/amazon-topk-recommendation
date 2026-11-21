"""[V11 순위 목적 진단] 조기 종료가 순위 모델을 덜 학습시켰나 — 트리 수에 따른 검증 지표·실제 Recall@20 — 담당: kwonyeonghun (권영훈)

rank_gate.py에서 순위 모델이 트리 240~1,371개로 들쭉날쭉하게 멈춤 (binary는 1,251·1,386개).
조기 종료 지표 pre@4(표본 안 상위 4개 정답 수)가 잡음이 커서 일찍 멈췄을 가능성 → 그렇다면 순위 목적이 나쁜 게 아니라 학습 부족.
ndcg_t20 설정으로 시드 42·43을 조기 종료 없이 3,000 트리 학습하며 검증 표본 지표(pre@4, ndcg@5, ndcg@20, map@20)를 매 트리 기록하고,
fold 42 B 전체 후보 Recall@20을 트리 수 격자에서 잼. 목적: 2단계(fold 32개)에서 쓸 조기 종료 지표를 고르는 것 (트리 수를 B로 고르지는 않음).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from rank_gate import FOLDS, VARIANTS, rank_dmat, sorted_frame  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

ROUNDS = 3000
GRID = [250, 500, 750, 1000, 1500, 2000, 2500, 3000]
METRICS = ["pre@4", "ndcg@5", "ndcg@20", "map@20"]


def main():
    import xgboost as xgb

    t0 = time.time()
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    paths = {}
    for o in FOLDS:
        a_half, b_half = R.halves(o, None, A)
        need = [MF.sub_file(a_half)] + ([MF.sub_file(b_half)] if o == SEED else [])
        paths[o] = [q.with_name(q.stem + "f.pkl") for q in need]
    tr_paths, dva_path = [paths[o][0] for o in FOLDS], paths[SEED][1]
    feats = R.feats_of(pd.read_pickle(tr_paths[0]).iloc[:5], "raw")
    assert len(feats) == 100

    dtr = rank_dmat(tr_paths, feats)
    Xv, yv, uv = sorted_frame(dva_path, feats)
    dva = xgb.QuantileDMatrix(Xv, yv, qid=uv.astype(np.uint32), ref=dtr, max_bin=R.XGB_PARAMS["max_bin"])
    del Xv
    models, curves = {}, {}
    for s in (42, 43):
        t = time.time()
        res = {}
        p = {**R.XGB_PARAMS, **VARIANTS["ndcg_t20"], "eval_metric": METRICS, "seed": s}
        models[s] = xgb.train(p, dtr, ROUNDS, evals=[(dva, "val")], evals_result=res, verbose_eval=False)
        curves[s] = {k: np.array(v) for k, v in res["val"].items()}
        np.savez(OUTPUT_DIR / "V11_gate" / f"rank_curve_s{s}.npz", **curves[s])
        log(f"seed {s}: {ROUNDS} 트리 ({time.time() - t:.0f}s)")
        for k, v in curves[s].items():
            a = int(np.argmax(v)) + 1
            # 이동 평균(101 트리)으로 잡음을 줄였을 때 최고 지점
            sm = np.convolve(v, np.ones(101) / 101, mode="valid")
            log(f"   {k}: 최고 {v.max():.4f} @ {a} 트리 | 이동평균 최고 @ {int(np.argmax(sm)) + 51} 트리 | "
                + ", ".join(f"{g}: {v[g - 1]:.4f}" for g in GRID))
    del dtr, dva

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    OB = R.load(R.halves(SEED, None, A)[1])
    assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
    OB["fr_s"], OB["fr_rank"] = np.load(OUTPUT_DIR / "V10_freedom" / "o42_B.npy")
    X = OB[feats].to_numpy(np.float32)
    del OB
    y = np.isin(u.astype(np.int64) * 100000 + i, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    pos = np.searchsorted(usB, u)

    def hits(score):
        o = np.lexsort((-score, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
        top = top[y[top]]
        return np.bincount(pos[top], minlength=len(usB)).astype(float)

    for s, m in models.items():
        row = []
        for g in GRID:
            p = np.empty(len(u), np.float32)
            for a in range(0, len(u), 2_000_000):
                p[a:a + 2_000_000] = m.predict(xgb.DMatrix(X[a:a + 2_000_000], feature_names=list(feats)),
                                               iteration_range=(0, g), output_margin=True)
            row.append(f"{g}: {hits(p).sum() / den.sum():.5f}")
        log(f"seed {s} B 전체 Recall@20 — " + ", ".join(row) + " (binary 단일: s42 0.07925, s43 0.07901)")
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
