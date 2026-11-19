"""실험 20 (최상윤) — fold 16개 × 두 번째 FREEDOM(d128) feature: V10 랭커 학습·로컬 평가. 일반 방법론 (순서 정보 무관).

실험 19(fold 8개)에서 기존 FREEDOM + d128 FREEDOM feature(--mode add)가 fold 6개 합산 +0.96% (CI 하한>0)로 채택 기준 통과.
여기서는 V9 구성(실험 15: A 유저 × fold 16개 오답 20% 표본, 확률 보정, A 내부 10% 조기 종료)에 같은 feature를 더함.
  xgbF16fr2 : XGBoost, 98 + FREEDOM 3 + d128 FREEDOM 3 (--mode replace면 98 + d128 3)
  신경망은 V9의 mlp16(98 feature, FREEDOM 없음)을 그대로 씀 (실험 15에서 FREEDOM 없는 신경망이 혼합에 더 좋았음)
평가: B1 × fold 42·1·2. 혼합 비중은 B1 반분 교차 선택. 기준: V9 구성(xgbF16 + mlp16 교차, 0.08455) 짝 비교.
fr2 feature: sean237333_fold16_fr2.py가 만든 표본 행 순서 배열.

    python .../sean237333_exp20_f16fr2.py --var d128 --mode add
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
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
import sean237333_exp19_frvar as X19  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_fold16_fr2 import fr2_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
NEW2 = X19.NEW2


def load_sub(o, side, var, mode):
    F = pd.read_pickle(sub_path(o, side))
    a = np.load(fr2_path(var, o, side))
    assert len(a) == len(F), "fr2 배열과 표본 행 수 불일치"
    cols = NEW2 if mode == "add" else E14.NEW
    for j, c in enumerate(cols):
        F[c] = a[:, j]
    return F


class SubIter(xgb.DataIter):
    def __init__(self, folds, side, var, mode, feats, drop_users, eval_users):
        self.folds, self.side, self.var, self.mode = folds, side, var, mode
        self.feats, self.drop, self.eval_users, self.i = feats, drop_users, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.folds):
            return 0
        F = load_sub(self.folds[self.i], self.side, self.var, self.mode)
        uu = F["user_id"].to_numpy()
        assert not np.isin(uu, self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        F = F[~np.isin(uu, self.drop)]
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def train_xgb(name, side, var, mode, feats, val_users, other_users):
    """X15.train_xgb와 같은 설정(조기 종료 AUC, 최대 6,000, 정체 200), 데이터만 fr2를 붙인 표본."""
    d = X15.MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    models, dtr, dva = [], None, None
    for sd in (42, 43, 44):
        q = d / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
            nt = int((d / f"seed{sd}.trees").read_text())
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(SubIter(list(ALL_FOLDS), side, var, mode, feats, val_users, other_users),
                                          max_bin=R.XGB_PARAMS["max_bin"])
                V = load_sub(ALL_FOLDS[0], side, var, mode)
                V = V[np.isin(V["user_id"].to_numpy(), val_users)]
                dva = xgb.QuantileDMatrix(V[feats].to_numpy(np.float32), label=V["y"].to_numpy(np.float32), ref=dtr)
                log(f"  [{name}] 학습 {dtr.num_row():,}행 x {len(feats)}열, 조기 종료용 {len(V):,}행 ({time.time() - t:.0f}s)")
                del V
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, X15.MAX_ROUNDS, evals=[(dva, "val")],
                          early_stopping_rounds=X15.ES, verbose_eval=False)
            nt = m.best_iteration + 1
            m.save_model(q)
            (d / f"seed{sd}.trees").write_text(str(nt))
            log(f"  [{name}] seed {sd}: 트리 {nt}개 (검증 AUC {m.best_score:.5f}, {time.time() - t:.0f}s)")
        models.append((m, nt))
    del dtr, dva
    return models


def feats_for(mode):
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    return feats0, feats0 + E14.NEW + (NEW2 if mode == "add" else [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", default="d128")
    ap.add_argument("--mode", default="add", choices=["add", "replace"])
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    feats0, feats = feats_for(args.mode)
    name = f"xgbF16fr2_{args.var}_{args.mode}"
    XM = train_xgb(name, 0, args.var, args.mode, feats, val_users, usB)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")

    train = load_train()
    H, den = {}, np.zeros(len(B1))
    for o in (42, 1, 2):
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        FB = X19.featurize(FB, E14.fold_embed(o, train, None, None), X19.var_embed(args.var, o, train, None, None, {}, 90), args.mode)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        px = X15.calibrate(np.mean([R.predict(m, FB, feats, nt) for m, nt in XM], axis=0))
        pm = np.load(X15.MDIR / f"predB1_o{o}_mlp16.npy")
        pv = np.load(X15.MDIR / f"predB1_o{o}_xgbF16.npy")
        assert len(pm) == len(px) == len(pv)
        np.save(X15.MDIR / f"predB1_o{o}_{name}.npy", px)
        C = {"xgbF16fr2": px, "xgbF16": pv}
        for m in X15.GRID:
            C[f"fr2+mlp16 {m:g}"] = (1 - m) * px + m * pm
        for k, v in C.items():
            H[k] = H.get(k, 0) + hits(u, i, v, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
        del FB
    rc = {k: h.sum() / den.sum() for k, h in H.items()}
    log(f"== B1 × 3 fold: xgbF16 {rc['xgbF16']:.5f}, {name} {rc['xgbF16fr2']:.5f}")
    log("  fr2+mlp16 " + " ".join(f"{m:g}:{rc[f'fr2+mlp16 {m:g}']:.5f}" for m in X15.GRID))
    paired(f"{name} − xgbF16 (fold 16개, XGBoost 단독)", H["xgbF16fr2"], H["xgbF16"], den)
    hc = X15.cross(H, den, "fr2+mlp16", B1)
    z = np.load(OUTPUT_DIR / "sean237333_hits3f_exp15.npz")
    assert np.array_equal(z["B1"], B1)
    paired(f"V10 구성({name} + mlp16 교차) − V9 구성(xgbF16 + mlp16 교차, 0.08455)", hc, z["cv_xgbF16pmlp16"], den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_exp20_{args.var}_{args.mode}.npz", B1=B1, den=den, cv=hc,
             **{k.replace(" ", "_").replace("+", "p"): v for k, v in H.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
