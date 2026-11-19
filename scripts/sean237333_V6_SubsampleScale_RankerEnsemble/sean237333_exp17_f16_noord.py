"""실험 17 (최상윤) — 실험 15(V9 구성)를 순서 feature(ord_cnt1·3·10·30, ord_w30) 없이 다시 학습·평가.

목적: 채택한 개선(fold 16개 + FREEDOM feature + 신경망 혼합)이 Dataset Ordering Artifact 없이도 효과가 있는지 확인 (규칙 §5).
조건은 실험 15와 같고 feature에서 'ord_'만 뺌. 같은 조건의 기준(xgb16_noord + mlp16_noord)과 짝 비교.
  xgb16_noord / xgbF16_noord / mlp16_noord, 혼합 비중은 B1 반분 교차 선택.
참고 비교: 순서 feature 포함 V9 구성(실험 15) − 순서 제외 V9 구성 = 순서 feature의 기여.

    python .../sean237333_exp17_f16_noord.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
FAMS = ("xgbF16+mlp16", "xgb16+mlp16")


def main() -> None:
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    paths = [sub_path(o, 0) for o in ALL_FOLDS]
    feats_all = R.feats_of(pd.read_pickle(paths[0]).iloc[:5].drop(columns=E14.NEW), "raw")
    feats0 = [c for c in feats_all if "ord_" not in c]
    featsF = feats0 + E14.NEW
    log(f"feature {len(feats_all)}개 중 순서 feature {len(feats_all) - len(feats0)}개 제외 → {len(feats0)}개 (+FREEDOM 3)")
    X16 = X15.train_xgb("xgb16_noord", paths, feats0, val_users, usB)
    XF16 = X15.train_xgb("xgbF16_noord", paths, featsF, val_users, usB)
    M16 = X15.train_mlp("mlp16_noord", paths, feats0, val_users)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")

    train = load_train()
    H, den = {}, np.zeros(len(B1))
    for o in (42, 1, 2):
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        FB = E14.add_feats(FB, E14.fold_embed(o, train, None, None))
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        P = {
            "xgb16": X15.calibrate(np.mean([R.predict(m, FB, feats0, nt) for m, nt in X16], axis=0)),
            "xgbF16": X15.calibrate(np.mean([R.predict(m, FB, featsF, nt) for m, nt in XF16], axis=0)),
            "mlp16": X15.calibrate(NN.predict(M16[1], M16[0].transform(FB[feats0].to_numpy(np.float32)))),
        }
        for k, v in P.items():
            np.save(X15.MDIR / f"predB1_o{o}_{k}_noord.npy", v)
        C = dict(P)
        for m in X15.GRID:
            C[f"xgbF16+mlp16 {m:g}"] = (1 - m) * P["xgbF16"] + m * P["mlp16"]
            C[f"xgb16+mlp16 {m:g}"] = (1 - m) * P["xgb16"] + m * P["mlp16"]
        for k, v in C.items():
            H[k] = H.get(k, 0) + hits(u, i, v, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
        del FB
    rc = {k: h.sum() / den.sum() for k, h in H.items()}
    log("== B1 × 3 fold 단독 Recall@20 (순서 feature 제외)")
    for k in ("xgb16", "xgbF16", "mlp16"):
        log(f"  {k:8s} {rc[k]:.5f}")
    for fam in FAMS:
        log(f"  {fam:14s} " + " ".join(f"{m:g}:{rc[f'{fam} {m:g}']:.5f}" for m in X15.GRID))
    log("== 짝 비교 (순서 feature 제외 조건)")
    paired("xgbF16 − xgb16 (FREEDOM 효과)", H["xgbF16"], H["xgb16"], den)
    hc = {fam: X15.cross(H, den, fam, B1) for fam in FAMS}
    paired("xgbF16+mlp16 교차 − xgb16+mlp16 교차 (혼합에서 FREEDOM 효과)", hc[FAMS[0]], hc[FAMS[1]], den)
    paired("xgbF16+mlp16 교차 − xgbF16 단독 (신경망 혼합 효과)", hc[FAMS[0]], H["xgbF16"], den)
    z = np.load(OUTPUT_DIR / "sean237333_hits3f_exp15.npz")
    assert np.array_equal(z["B1"], B1)
    paired("V9 구성(순서 포함) − V9 구성(순서 제외) = 순서 feature 기여", z["cv_xgbF16pmlp16"], hc[FAMS[0]], den)
    np.savez(OUTPUT_DIR / "sean237333_hits3f_exp17_noord.npz", B1=B1, den=den,
             **{k.replace(" ", "_").replace("+", "p"): v for k, v in H.items()},
             **{f"cv_{k.replace('+', 'p')}": v for k, v in hc.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
