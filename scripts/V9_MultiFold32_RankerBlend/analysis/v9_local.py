"""V9 설계 근거 — 학습 fold를 16개 → 32개로 늘리면 3종 랭커와 혼합이 얼마나 좋아지는가.

V8 로컬 비교와 같은 방식: 학습 = 각 fold의 A 유저(정답이 후보에 있는 유저, 오답 20% 표본), 평가 = fold 42의 B 유저 (18,022명).
조기 종료 = fold 42 B 유저 표본. 비교 기준 = V8 로컬 예측(outputs/V8_local/pred8.npz, fold 16개). 같은 후보에 대한 짝 비교.
[V9] 학습 행이 2배라 메모리 때문에 CatBoost·신경망은 오답을 절반만 씀 (최종 학습과 같은 비율 관계를 유지).

    python scripts/V9_MultiFold32_RankerBlend/analysis/v9_local.py
"""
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

D, D8 = OUTPUT_DIR / "V9_local", OUTPUT_DIR / "V8_local"
SEEDS2, MLP_SEEDS = (42, 43), (42, 43, 44, 45, 46)  # V8 로컬과 같은 시드 수
KEEP_CAT, KEEP_MLP = 0.5, 0.5


def matched_val(path, keep):
    """검증 표본의 오답을 keep 비율만 남긴 파일 (학습 표본과 오답 비율을 맞춤)."""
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
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)

    paths = [MF.subs_of(o, A)[0] for o in MF.TRAIN_FOLDS]
    hb = R.halves(SEED, None, A)[1]
    dva = MF.sub_file(hb)
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    log(f"학습 fold {len(paths)}개 (A 유저, 오답 {MF.NEG_RATE:.0%} 표본; CatBoost·신경망은 그중 {KEEP_CAT:.0%})")
    MF.train_xgb(D, paths, feats, SEEDS2, dva)  # 조기 종료 기준 AUC → 오답 비율과 무관
    # CatBoost·신경망은 로그 손실로 조기 종료 → 검증 표본도 학습과 같은 오답 비율이어야 함 (학습 오답을 keep만큼 더 줄였으므로)
    MF.train_cat(D, paths, feats, SEEDS2, KEEP_CAT, matched_val(dva, KEEP_CAT))
    MF.train_mlp(D, paths, feats, MLP_SEEDS, matched_val(dva, KEEP_MLP), keep_neg=KEEP_MLP)

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    if not (D / "pred9.npz").exists():
        t = time.time()
        OB = R.load(hb)
        assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
        M = MF.Models(D, SEEDS2, SEEDS2, MLP_SEEDS, MF.NEG_RATE, MF.NEG_RATE * KEEP_CAT, MF.NEG_RATE * KEEP_MLP)
        np.savez(D / "pred9.npz", **M.predict(OB, feats))
        del OB, M
        log(f"B 유저 {len(u):,}행 예측 ({time.time() - t:.0f}s)")
    p9, p8 = dict(np.load(D / "pred9.npz")), dict(np.load(D8 / "pred8.npz"))

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)

    def rc(h):
        return h.sum() / den.sum()

    log("== fold 16개 (V8 로컬) vs 32개 (V9), fold 42 B 유저")
    for k in ("xgb", "cat", "mlp"):
        h8, h9 = hits(p8[k]), hits(p9[k])
        log(f"  {k}: {rc(h8):.5f} → {rc(h9):.5f}")
        R.paired(f"{k} fold 32개 − 16개", h9, h8, den)
    h8, h9 = hits(MF.blend(p8)), hits(MF.blend(p9))
    log(f"  혼합 (V8 비중): V8 {rc(h8):.5f} → V9 {rc(h9):.5f}")
    R.paired("V9 혼합 − V8 혼합", h9, h8, den)
    np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_V9_blend.npy", np.stack([usB, h9, den]))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
