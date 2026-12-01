"""[주 시스템 B = A(V13) 코드 + [V14] 변경, 3단계] 로컬 검증 — 학습 fold 32개로 두 갈래(v12, v13)를 같은 방식으로 학습해 비교, 혼합 비중 결정 — 담당: kwonyeonghun (권영훈)

V12 로컬(v12_local.py)과 같은 방식에서 두 가지만 다르다:
  - 비교 기준을 같은 fold 결과에서 만든 v12 갈래로 둔다 (다른 PC에서도 V12와 V13을 같은 조건에서 비교할 수 있게).
  - CatBoost는 V12 결정(비중 0)에 따라 빼고 XGBoost(시드 2개) + 신경망(시드 5개)만 쓴다.
학습 = fold 32개 A 유저 표본, 조기 종료 = fold 42 B 표본, 평가 = fold 42 B 유저 전체 후보.
혼합 = (1 − w)·XGBoost + w·신경망, w ∈ {0, 0.1, …, 0.6}. B 유저를 반으로 나눠 한쪽에서 w를 고르고 다른 쪽에서 평가(교차).
판정(미리 정함): v13 교차 > v12 교차 이면 go. 최종 비중은 v13의 B 전체 최고 w. 결과: outputs/V14/decision.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as C  # noqa: E402
import multifold_training as MF  # noqa: E402
import mlp_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402
from base_features import log  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

SEEDS2 = (42, 43)
KEEP_MLP = 0.5


def matched_val(path, keep):
    out = path.with_name(path.stem + f"_k{round(keep * 100)}.pkl")
    if not out.exists():
        F = pd.read_pickle(path)
        F = F[(F["y"].to_numpy() == 1) | (np.random.default_rng(12).random(len(F)) < keep)]
        pd.to_pickle(F.reset_index(drop=True), out)
    return out


def predict_arm(arm, feats, mdir):
    import xgboost as xgb

    pf = mdir / "pred.npz"
    if pf.exists():
        return dict(np.load(pf))
    E = pd.read_pickle(C.eval_path(arm))
    out = {"xgb": np.zeros(len(E)), "mlp": np.zeros(len(E))}
    xm = []
    for s in SEEDS2:
        m = xgb.Booster()
        m.load_model(mdir / f"xgb_s{s}.json")
        xm.append((m, int((mdir / f"xgb_s{s}.trees").read_text())))
    prep = pd.read_pickle(mdir / "mlp_prep.pkl")
    mm = [NN.load(mdir / f"mlp_s{s}.pt", prep.dim) for s in C.MLP_SEEDS]
    for a in range(0, len(E), 2_000_000):
        X = E.iloc[a:a + 2_000_000][feats].to_numpy(np.float32)
        d = xgb.DMatrix(X, feature_names=list(feats))
        for m, nt in xm:
            out["xgb"][a:a + 2_000_000] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE) / len(xm)
        Xt = prep.transform(X)
        for m in mm:
            out["mlp"][a:a + 2_000_000] += MF.calibrate(NN.predict([m], Xt), MF.NEG_RATE * KEEP_MLP) / len(mm)
        del X, d, Xt
    res = {"u": E["user_id"].to_numpy(), "i": E["item_id"].to_numpy(), **{k: v.astype(np.float32) for k, v in out.items()}}
    np.savez(pf, **res)
    return res


def main():
    t0 = time.time()
    _, va = split_per_user(load_train(), seed=C.EVAL_FOLD)
    gt = gt_from_df(va)
    _, _, B = C.users_AB()
    usB = np.array(sorted(x for x in B if x in gt))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    vkey = va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy()
    half = np.random.default_rng(7).random(len(usB)) < 0.5
    allf = R.feats_of(pd.read_pickle(C.sub_path(C.EVAL_FOLD, "A", "v13")).iloc[:5], "raw")
    rate = lambda h: h.sum() / den.sum()  # noqa: E731

    H, CV, best, singles = {}, {}, {}, {}
    for arm in C.ARMS:
        feats = C.feats_for(allf, arm)
        mdir = C.OUT / "local" / arm
        mdir.mkdir(parents=True, exist_ok=True)
        paths = [C.sub_path(o, "A", arm) for o in C.TRAIN_FOLDS]
        dva = C.sub_path(C.EVAL_FOLD, "B", arm)
        log(f"[{arm}] 학습 fold {len(paths)}개, 특징 {len(feats)}개")
        MF.train_xgb(mdir, paths, feats, SEEDS2, dva)
        MF.train_mlp(mdir, paths, feats, C.MLP_SEEDS, matched_val(dva, KEEP_MLP), keep_neg=KEEP_MLP)
        z = predict_arm(arm, feats, mdir)
        u, i = z["u"], z["i"]
        y = np.isin(u.astype(np.int64) * 100000 + i, vkey)
        pos = np.searchsorted(usB, u)

        def hits(score):
            o = np.lexsort((-score, u))
            uo = u[o]
            first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
            top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
            top = top[y[top]]
            return np.bincount(pos[top], minlength=len(usB)).astype(float)

        Hw = {w: hits((1 - w) * z["xgb"] + w * z["mlp"]) for w in C.WM_GRID}
        singles[arm] = {"xgb": rate(Hw[0.0]), "mlp": rate(hits(z["mlp"]))}
        cv, ch = np.zeros(len(usB)), []
        for h in (half, ~half):
            w = max(C.WM_GRID, key=lambda w: Hw[w][h].sum())
            ch.append(w)
            cv[~h] = Hw[w][~h]
        CV[arm], H[arm] = cv, Hw
        best[arm] = max(C.WM_GRID, key=lambda w: Hw[w].sum())
        log(f"[{arm}] XGBoost 단독 {singles[arm]['xgb']:.5f}, 신경망 단독 {singles[arm]['mlp']:.5f} | 비중별 "
            + ", ".join(f"w{w}: {rate(Hw[w]):.5f}" for w in C.WM_GRID) + f" | 교차 {rate(cv):.5f} (고른 w {ch})")
    R.paired("v13 교차 − v12 교차 (fold 32개, 같은 B 유저)", CV["v13"], CV["v12"], den)
    go = bool(CV["v13"].sum() > CV["v12"].sum())
    mdir = C.OUT / "local" / "v13"
    dec = {"arm": "v13", "go": go, "w_mlp": best["v13"], "cv_v13": rate(CV["v13"]), "cv_v12": rate(CV["v12"]),
           "full_best_v13": rate(H["v13"][best["v13"]]), "full_best_v12": rate(H["v12"][best["v12"]]), "singles": singles,
           "xgb_trees": [int((mdir / f"xgb_s{s}.trees").read_text()) for s in SEEDS2],
           "mlp_epochs": [int((mdir / f"mlp_s{s}.epochs").read_text()) for s in C.MLP_SEEDS]}
    (C.OUT / "decision.json").write_text(json.dumps(dec, indent=1))
    log(f"결정: {dec} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
