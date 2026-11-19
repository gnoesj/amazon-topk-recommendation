"""실험 18b (최상윤) — [순서 정보] 실험 18 결과의 독립 검증: 평가에 안 쓴 분할 fold 3·4·5에서 재평가 (재학습 없음).

실험 18(fold 42·1·2 평가)에서 xgbF + coh(이웃 일관성) +0.93% (CI 하한>0), + rord +0.36%, + 둘 다 +0.30%로 일관성이 없어
학습 잡음 여부를 확인. 이미 학습된 모델(실험 14 xgbF, 실험 18 각 조건)을 그대로 B1 × fold 3·4·5에 적용.
누수 없음: 모든 모델은 A 유저 × fold 42·1·2·3~7로 학습, B1은 학습에 없음. 분할 fold 3·4·5는 이번 평가에 처음 사용.

    python .../sean237333_exp18b_indep.py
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
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp18_ordfeat as X18  # noqa: E402
from gnoesj_features import load_block_rank, log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import ROUNDS, SEEDS, hits, setup, split_b  # noqa: E402
from sean237333_ordprobe2 import coherence  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (3, 4, 5)


def load(d, name):
    out = []
    for sd in SEEDS:
        m = xgb.Booster()
        m.load_model(d / name.format(sd=sd))
        out.append(m)
    return out


def main() -> None:
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    rank = load_block_rank()
    half = R.halves(42, None, A)[0]
    feats0 = R.feats_of(pd.read_pickle(half.with_name(half.stem + "pos.pkl")).iloc[:5], "raw")
    base_f = feats0 + E14.NEW
    models = {"xgbF": (load(E14.EDIR / ".", "xgb_seed{sd}.json"), base_f)}
    for s in ("rord", "coh", "cohrord"):
        models[s] = (load(X18.MDIR / s, "seed{sd}.json"), base_f + X18.SETS[s])
    H = {k: np.zeros(len(B1)) for k in models}
    den = np.zeros(len(B1))
    for o in FOLDS:
        t = time.time()
        tr, va = split_per_user(train, seed=o)
        F = R.load(R.halves(o, None, A)[1])
        F = F[np.isin(F["user_id"].to_numpy(), B1)].reset_index(drop=True)
        F = X18.add_new(E14.add_feats(F, E14.fold_embed(o, train, None, None)), coherence(tr, B1, rank))
        gt = gt_from_df(va)
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        msg = []
        for k, (ms, fs) in models.items():
            p = np.mean([R.predict(m, F, fs, ROUNDS) for m in ms], axis=0)
            h = hits(u, i, p, gt1, B1)
            H[k] += h
            msg.append(f"{k} {h.sum() / dd.sum():.5f}")
        den += dd
        log(f"  fold {o}: " + ", ".join(msg) + f" ({time.time() - t:.0f}s)")
        del F
    log("== 독립 fold 3·4·5 (B1) Recall@20: " + ", ".join(f"{k} {h.sum() / den.sum():.5f}" for k, h in H.items()))
    for k in ("rord", "coh", "cohrord"):
        paired(f"[순서·독립 fold] xgbF + {k} − xgbF", H[k], H["xgbF"], den)
    np.savez(OUTPUT_DIR / "sean237333_hits3f_exp18b_indep.npz", B1=B1, den=den, **H)
    # 6개 fold 합산 (42·1·2 + 3·4·5)
    for k in ("rord", "coh", "cohrord"):
        z = np.load(OUTPUT_DIR / f"sean237333_hits3f_exp18_{k}.npz")
        assert np.array_equal(z["B1"], B1)
        paired(f"[순서·fold 6개 합산] xgbF + {k} − xgbF", z["new"] + H[k], z["base"] + H["xgbF"], z["den"] + den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
