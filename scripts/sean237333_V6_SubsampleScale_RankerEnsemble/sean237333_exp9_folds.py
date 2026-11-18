"""실험 9 (최상윤) — 랭커 학습 fold 3개 → 8개 (같은 A 유저의 서로 다른 10% 숨김 분할을 학습 데이터로 추가).

근거: 유저당 숨긴 정답이 1~2개뿐이라 양성 예시가 적다. fold 3~7 캐시(V4 서브샘플용)는 같은 방식으로 만든
라벨 있는 분할이라, feature 재생성 없이 학습 데이터(양성 예시)를 약 2.7배로 늘릴 수 있다.
학습: A 유저만 (fold 42·1·2·3·4·5·6·7). 평가: B1 유저 × fold 42·1·2 B 절반 (exp8과 같은 3-fold).
비교 기준: exp8의 XGBoost 단독(fold 3개 학습, 같은 설정, 시드 3개) 0.07923.

    python .../sean237333_exp9_folds.py [--folds 42 1 2 3 4 5 6 7]
"""
import argparse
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
from sean237333_local import ROUNDS, SEEDS, hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

EVAL_FOLDS = (42, 1, 2)


class PartIter(xgb.DataIter):
    """fold별 학습 파일을 하나씩 읽어 QuantileDMatrix에 넣는다 (전체를 한 번에 메모리에 올리지 않음)."""

    def __init__(self, paths, feats, eval_users):
        self.paths, self.feats, self.eval_users, self.i = paths, feats, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        assert not np.isin(F["user_id"].unique(), self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5, 6, 7])
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    paths = []
    for o in args.folds:
        half = R.halves(o, None, A)[0]
        R.load_train_part(half)
        paths.append(half.with_name(half.stem + "pos.pkl"))
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    log(f"학습 fold {args.folds} 준비 ({time.time() - t0:.0f}s)")
    tagname = f"exp9_f{len(args.folds)}"
    mdir = OUTPUT_DIR / f"sean237333_V6_{tagname}"
    mdir.mkdir(exist_ok=True)
    models, dtr = [], None
    for sd in SEEDS:
        q = mdir / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(PartIter(paths, feats, usB), max_bin=R.XGB_PARAMS["max_bin"])
                log(f"  학습 행렬 {dtr.num_row():,}행 ({time.time() - t:.0f}s)")
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
            log(f"  seed {sd} 학습 ({time.time() - t:.0f}s)")
        models.append(m)
    del dtr

    train = load_train()
    h_new, h_base, den = np.zeros(len(B1)), np.zeros(len(B1)), np.zeros(len(B1))
    for o in EVAL_FOLDS:
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        d = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        preds = [R.predict(m, FB, feats, ROUNDS) for m in models]
        z = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}.npz")
        base = np.mean([z[f"xgb{j}"] for j in range(3)], axis=0)
        hn, hb = hits(u, i, np.mean(preds, axis=0), gt1, B1), hits(u, i, base, gt1, B1)
        per = [hits(u, i, p, gt1, B1).sum() / d.sum() for p in preds]
        log(f"  fold {o}: 새 {hn.sum() / d.sum():.5f} (시드별 " + " / ".join(f"{x:.5f}" for x in per)
            + f") | 기준(fold 3개 학습) {hb.sum() / d.sum():.5f}")
        h_new += hn
        h_base += hb
        den += d
        np.save(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}_{tagname}.npy", np.mean(preds, axis=0).astype(np.float32))
        del FB
    log(f"== 3-fold: 학습 fold {len(args.folds)}개 {h_new.sum() / den.sum():.5f} vs fold 3개 {h_base.sum() / den.sum():.5f}")
    paired(f"fold {len(args.folds)}개 − fold 3개", h_new, h_base, den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_{tagname}.npz", B1=B1, den=den, new=h_new, base=h_base)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
