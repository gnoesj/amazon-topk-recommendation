"""실험 10 (최상윤) — 학습 데이터가 2.7배(fold 8개)가 된 뒤 랭커 용량(트리 수·잎 수)이 맞는지 확인.

모델: A 유저 × fold 8개 (실험 9와 같은 데이터), 시드 42 하나.
  (a) 잎 31개(기존), 3,600 rounds 학습 → 1,200/1,800/2,400/3,000/3,600 트리에서 평가
  (b) 잎 63개, 2,400 rounds 학습 → 1,200/1,800/2,400 트리에서 평가
평가: B1 × 3 fold. 비교 기준: 같은 데이터·시드 42·잎 31·1,800 트리 (실험 9 seed42 모델과 같은 설정).
트리 수 선택은 개발용 B1에서 몇 개 설정 중 고르는 것 (B2 미사용).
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
from sean237333_exp9_folds import EVAL_FOLDS, PartIter  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
CONFIGS = {"leaves31": ({"max_leaves": 31}, 3600, (1200, 1800, 2400, 3000, 3600)),
           "leaves63": ({"max_leaves": 63}, 2400, (1200, 1800, 2400))}


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    paths = [R.halves(o, None, A)[0].with_name(f"kwonyeonghun_F9_o{o}_Apos.pkl") for o in FOLDS]
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    mdir = OUTPUT_DIR / "sean237333_V6_exp10"
    mdir.mkdir(exist_ok=True)
    models, dtr = {}, None
    for name, (p, rounds, _) in CONFIGS.items():
        q = mdir / f"{name}_s42.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            if dtr is None:
                dtr = xgb.QuantileDMatrix(PartIter(paths, feats, usB), max_bin=R.XGB_PARAMS["max_bin"])
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, **p, "seed": 42}, dtr, rounds)
            m.save_model(q)
            log(f"  {name} {rounds} rounds 학습 ({time.time() - t:.0f}s)")
        models[name] = m
    del dtr
    train = load_train()
    res, den = {}, np.zeros(len(B1))
    for o in EVAL_FOLDS:
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        for name, (_, _, points) in CONFIGS.items():
            for n in points:
                key = f"{name}@{n}"
                res[key] = res.get(key, 0) + hits(u, i, R.predict(models[name], FB, feats, n), gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
        del FB
    base = res["leaves31@1800"]
    log("== B1 × 3 fold (시드 42 하나)")
    for k, h in res.items():
        log(f"  {k:16s} {h.sum() / den.sum():.5f}  ({(h.sum() / base.sum() - 1) * 100:+.2f}%)")
    for k, h in res.items():
        if k != "leaves31@1800":
            paired(f"{k} − leaves31@1800", h, base, den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
