"""[V12 2단계] 로컬 검증 — 새 후보(L3AE-Qwen 상위 100) + 특징 102개로 3종 랭커가 V10보다 좋은가, 비중은? — 담당: kwonyeonghun (권영훈)

V10 로컬(analysis/v10_local.py)과 같은 방식:
  학습 = fold 32개의 A 유저 표본 (outputs/V12/o*_Asub.pkl), 조기 종료 = fold 42 B 표본, 평가 = fold 42 B 유저 전체 후보 (분모 = 전체 정답).
  XGBoost (시드 2개)·신경망 (시드 5개) = 특징 102개 전부.
  CatBoost (시드 2개) = 두 가지를 학습해 교차 선택으로 고름: full(102개) / base(98개 = FREEDOM·L3AE 특징 제외, V10이 고른 V9식).
  혼합 비중 격자 (V10과 같음) x CatBoost 종류 → B 유저를 반으로 나눠 한쪽에서 고르고 다른 쪽에서 평가 (교차).
비교 기준 = V10 로컬 교차 평가를 같은 코드로 다시 계산 (V10_local/pred10.npz, V9_local/pred9.npz, V10 후보) → 같은 유저 쌍 비교.
결정(V12_local/decision.json): V12 교차 > V10 교차일 때만 go=True (미리 정한 규칙). 최종 구성은 B 전체에서 가장 좋은 조합·비중.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import nn_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

D, D12 = OUTPUT_DIR / "V12_local", OUTPUT_DIR / "V12"
SEEDS2, MLP_SEEDS = (42, 43), (42, 43, 44, 45, 46)
KEEP_CAT, KEEP_MLP = 0.5, 0.5
WC, WM = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6], [0.1, 0.2, 0.3, 0.4, 0.5]
NEW = ("fr_s", "fr_rank", "s_l3q", "l3q_rank")


def matched_val(path, keep):
    out = path.with_name(path.stem + f"k{round(keep * 100)}.pkl")
    if not out.exists():
        F = pd.read_pickle(path)
        F = F[(F["y"].to_numpy() == 1) | (np.random.default_rng(12).random(len(F)) < keep)]
        pd.to_pickle(F.reset_index(drop=True), out)
    return out


def main():
    import xgboost as xgb
    from catboost import CatBoostClassifier

    t0 = time.time()
    D.mkdir(exist_ok=True)
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)

    paths = [D12 / f"o{o}_Asub.pkl" for o in MF.TRAIN_FOLDS]
    dva = D12 / "o42_Bsub.pkl"
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    cat_base = [c for c in feats if c not in NEW]
    assert len(feats) == 102 and len(cat_base) == 98, (len(feats), len(cat_base))
    log(f"학습 fold {len(paths)}개, 특징 {len(feats)}개 (CatBoost base {len(cat_base)}개)")
    MF.train_xgb(D, paths, feats, SEEDS2, dva)
    for name, fs in (("cat_full", feats), ("cat_base", cat_base)):
        (D / name).mkdir(exist_ok=True)
        MF.train_cat(D / name, paths, fs, SEEDS2, KEEP_CAT, matched_val(dva, KEEP_CAT))
    MF.train_mlp(D, paths, feats, MLP_SEEDS, matched_val(dva, KEEP_MLP), keep_neg=KEEP_MLP)

    pf = D / "pred12.npz"
    if not pf.exists():
        t = time.time()
        E = pd.read_pickle(D12 / "o42_Beval.pkl")
        out = {k: np.zeros(len(E)) for k in ("xgb", "cat_full", "cat_base", "mlp")}
        xm = []
        for s in SEEDS2:
            m = xgb.Booster()
            m.load_model(D / f"xgb_s{s}.json")
            xm.append((m, int((D / f"xgb_s{s}.trees").read_text())))
        cm = {}
        for name in ("cat_full", "cat_base"):
            cm[name] = []
            for s in SEEDS2:
                m = CatBoostClassifier()
                m.load_model(str(D / name / f"cat_s{s}.cbm"))
                cm[name].append(m)
        prep = pd.read_pickle(D / "mlp_prep.pkl")
        mm = [NN.load(D / f"mlp_s{s}.pt", prep.dim) for s in MLP_SEEDS]
        for a in range(0, len(E), 2_000_000):
            X = E.iloc[a:a + 2_000_000][feats].to_numpy(np.float32)
            Xc = E.iloc[a:a + 2_000_000][cat_base].to_numpy(np.float32)
            d = xgb.DMatrix(X, feature_names=list(feats))
            for m, nt in xm:
                out["xgb"][a:a + 2_000_000] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE) / len(xm)
            for name, XX in (("cat_full", X), ("cat_base", Xc)):
                for m in cm[name]:
                    out[name][a:a + 2_000_000] += MF.calibrate(m.predict(XX, prediction_type="Probability", thread_count=12)[:, 1],
                                                               MF.NEG_RATE * KEEP_CAT) / len(cm[name])
            Xt = prep.transform(X)
            for m in mm:
                out["mlp"][a:a + 2_000_000] += MF.calibrate(NN.predict([m], Xt), MF.NEG_RATE * KEEP_MLP) / len(mm)
            del X, Xc, d, Xt
        np.savez(pf, u=E["user_id"].to_numpy(), i=E["item_id"].to_numpy(), **{k: v.astype(np.float32) for k, v in out.items()})
        log(f"fold 42 B 유저 {len(E):,}행 예측 ({time.time() - t:.0f}s)")
        del E
    z = dict(np.load(pf))
    u, i = z["u"], z["i"]
    vkey = va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy()

    def hits_fn(u_, i_):
        y = np.isin(u_.astype(np.int64) * 100000 + i_, vkey)
        pos = np.searchsorted(usB, u_)

        def hits(score):
            o = np.lexsort((-score, u_))
            uo = u_[o]
            first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
            top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
            top = top[y[top]]
            return np.bincount(pos[top], minlength=len(usB)).astype(float)
        return hits

    half = np.random.default_rng(7).random(len(usB)) < 0.5  # v10_local.py와 같은 나눔

    def cv(H, keys):
        out, ch = np.zeros(len(usB)), []
        for h in (half, ~half):
            g = max(keys, key=lambda g: H[g][h].sum())
            ch.append(g)
            out[~h] = H[g][~h]
        return out, ch

    rate = lambda h: h.sum() / den.sum()  # noqa: E731
    hits12 = hits_fn(u, i)
    for k in ("xgb", "cat_full", "cat_base", "mlp"):
        log(f"  V12 {k} 단독: {rate(hits12(z[k])):.5f}")
    H12 = {}
    for c in ("cat_full", "cat_base"):
        P = {"xgb": z["xgb"], "cat": z[c], "mlp": z["mlp"]}
        for wc in WC:
            for wm in WM:
                H12[(c, wc, wm)] = hits12(MF.blend(P, wc, wm))
    c12, ch12 = cv(H12, list(H12))

    # V10 로컬 교차 (v10_local.py와 같은 계산)
    u10, i10 = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    hits10 = hits_fn(u10, i10)
    p10, p9 = dict(np.load(OUTPUT_DIR / "V10_local" / "pred10.npz")), dict(np.load(OUTPUT_DIR / "V9_local" / "pred9.npz"))
    src = {"": p9, "F": p10}
    H10 = {}
    for cmb in itertools.product(["", "F"], repeat=3):
        P = {k: src[f][k] for k, f in zip(("xgb", "cat", "mlp"), cmb)}
        for wc in WC:
            for wm in WM:
                H10[(cmb, wc, wm)] = hits10(MF.blend(P, wc, wm))
    c10, ch10 = cv(H10, list(H10))
    log(f"== 교차 선택: V10 {rate(c10):.5f} (고른 것 {ch10}) | V12 {rate(c12):.5f} (고른 것 {ch12})")
    R.paired("V12 교차 − V10 교차 (같은 B 유저)", c12, c10, den)
    best = max(H12, key=lambda g: H12[g].sum())
    log("V12 B 전체 상위 5: " + " | ".join(f"{g} {rate(H12[g]):.5f}" for g in sorted(H12, key=lambda g: -H12[g].sum())[:5])
        + f" | V10 B 전체 최고 {rate(H10[max(H10, key=lambda g: H10[g].sum())]):.5f}")
    go = bool(c12.sum() > c10.sum())
    dec = {"cat": best[0], "w_cat": best[1], "w_mlp": best[2], "go": go, "cv_v12": rate(c12), "cv_v10": rate(c10),
           "full_best": rate(H12[best])}
    (D / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1))
    np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_V12_blend.npy", np.stack([usB, H12[best], den]))
    log(f"결정: {dec}")
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
