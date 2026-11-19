"""V10 설계 근거 — FREEDOM 특징을 넣은 3종 랭커가 V9보다 좋은가, 어느 랭커에 넣고 어떤 비중으로 섞을까 — 담당: kwonyeonghun (권영훈)

V9 로컬과 같은 방식: 학습 = fold 32개의 A 유저 표본(FREEDOM 특징을 붙인 사본), 평가 = fold 42 B 유저 전체 후보 (18,022명).
FREEDOM 특징이 있는 XGBoost·CatBoost·신경망(F)을 새로 학습하고, V9 로컬 예측(특징 없음)과 조합:
  랭커마다 F 버전 / V9 버전 (2 x 2 x 2) x 비중 격자. B 유저를 반으로 나눠 한쪽에서 고르고 다른 쪽에서 평가 (교차).
결정(V10_local/decision.json): 교차 평가가 V9 구성(셋 다 V9 버전, 같은 방식으로 비중 선택)보다 높을 때만 go=True.
최종 구성은 B 유저 전체에서 가장 좋은 조합·비중 (기대 효과는 교차 평가 값으로 봄).
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

D, D9, DF = OUTPUT_DIR / "V10_local", OUTPUT_DIR / "V9_local", OUTPUT_DIR / "V10_freedom"
SEEDS2, MLP_SEEDS = (42, 43), (42, 43, 44, 45, 46)
KEEP_CAT, KEEP_MLP = 0.5, 0.5
WC, WM = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6], [0.1, 0.2, 0.3, 0.4, 0.5]


def f_path(p):
    return p.with_name(p.stem + "f.pkl")


def matched_val(path, keep):
    out = path.with_name(path.stem + f"k{round(keep * 100)}.pkl")
    if not out.exists():
        F = pd.read_pickle(path)
        F = F[(F["y"].to_numpy() == 1) | (np.random.default_rng(12).random(len(F)) < keep)]
        pd.to_pickle(F.reset_index(drop=True), out)
    return out


def main():
    D.mkdir(exist_ok=True)
    t0 = time.time()
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)

    paths = [f_path(MF.subs_of(o, A)[0]) for o in MF.TRAIN_FOLDS]
    hb = R.halves(SEED, None, A)[1]
    dva = f_path(MF.sub_file(hb))
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    assert "fr_s" in feats and "fr_rank" in feats
    log(f"학습 fold {len(paths)}개, feature {len(feats)}개 (FREEDOM 2개 포함)")
    MF.train_xgb(D, paths, feats, SEEDS2, dva)
    MF.train_cat(D, paths, feats, SEEDS2, KEEP_CAT, matched_val(dva, KEEP_CAT))
    MF.train_mlp(D, paths, feats, MLP_SEEDS, matched_val(dva, KEEP_MLP), keep_neg=KEEP_MLP)

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    if not (D / "pred10.npz").exists():
        t = time.time()
        OB = R.load(hb)
        assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
        OB["fr_s"], OB["fr_rank"] = np.load(DF / "o42_B.npy")
        M = MF.Models(D, SEEDS2, SEEDS2, MLP_SEEDS, MF.NEG_RATE, MF.NEG_RATE * KEEP_CAT, MF.NEG_RATE * KEEP_MLP)
        np.savez(D / "pred10.npz", **M.predict(OB, feats))
        del OB, M
        log(f"B 유저 {len(u):,}행 예측 ({time.time() - t:.0f}s)")
    p10, p9 = dict(np.load(D / "pred10.npz")), dict(np.load(D9 / "pred9.npz"))

    y = np.isin(u.astype(np.int64) * 100000 + i, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    pos = np.searchsorted(usB, u)

    def hits(score):
        o = np.lexsort((-score, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
        top = top[y[top]]
        return np.bincount(pos[top], minlength=len(usB)).astype(float)

    log("== 랭커별: V9 (FREEDOM 없음) → V10 (FREEDOM 특징), fold 42 B 유저")
    for k in ("xgb", "cat", "mlp"):
        h9, h10 = hits(p9[k]), hits(p10[k])
        log(f"  {k}: {h9.sum() / den.sum():.5f} → {h10.sum() / den.sum():.5f}")
        R.paired(f"{k} FREEDOM − V9", h10, h9, den)

    # 조합 x 비중
    src = {"": p9, "F": p10}
    combos = list(itertools.product(["", "F"], repeat=3))  # (xgb, cat, mlp)
    H = {}
    for c in combos:
        P = {k: src[f][k] for k, f in zip(("xgb", "cat", "mlp"), c)}
        for wc in WC:
            for wm in WM:
                H[(c, wc, wm)] = hits(MF.blend(P, wc, wm))
    log(f"조합 {len(combos)}개 x 비중 {len(WC) * len(WM)}개 평가 ({time.time() - t0:.0f}s)")
    half = np.random.default_rng(7).random(len(usB)) < 0.5

    def cv(keys):
        out, ch = np.zeros(len(usB)), []
        for h in (half, ~half):
            g = max(keys, key=lambda g: H[g][h].sum())
            ch.append(g)
            out[~h] = H[g][~h]
        return out, ch

    k9 = [g for g in H if g[0] == ("", "", "")]
    c9, ch9 = cv(k9)
    c10, ch10 = cv(list(H))
    log(f"== 교차 선택: V9 구성 {c9.sum() / den.sum():.5f} (고른 비중 {[(g[1], g[2]) for g in ch9]})")
    log(f"   V10 (조합·비중 모두 선택) {c10.sum() / den.sum():.5f} (고른 것 {ch10})")
    R.paired("V10 교차 − V9 교차", c10, c9, den)
    best = max(H, key=lambda g: H[g].sum())
    log("B 유저 전체 상위 5: " + " | ".join(f"{g} {H[g].sum() / den.sum():.5f}" for g in sorted(H, key=lambda g: -H[g].sum())[:5]))
    go = bool(c10.sum() > c9.sum())
    dec = {"xgb": best[0][0], "cat": best[0][1], "mlp": best[0][2], "w_cat": best[1], "w_mlp": best[2], "go": go,
           "cv_v10": c10.sum() / den.sum(), "cv_v9": c9.sum() / den.sum(), "full_best": H[best].sum() / den.sum()}
    (D / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1))
    log(f"결정: {dec}")
    np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_V10_blend.npy", np.stack([usB, H[best], den]))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
