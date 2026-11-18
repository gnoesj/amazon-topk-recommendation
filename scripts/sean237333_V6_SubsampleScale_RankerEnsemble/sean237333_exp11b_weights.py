"""실험 11b (최상윤) — V8 혼합 비중의 교차 선택 (실험 11 예측 캐시 재사용, 학습 없음).
  --xgb exp14 : xgb8 대신 실험 14 모델(xgb8 + FREEDOM feature) 예측을 씀 (기준 xgb8도 그 모델).

구성 두 가지 × 신경망 비중 m ∈ {0, 0.1, …, 0.7}:
  X+M   : (1−m)·xgb8 + m·mlp8
  XC+M  : (1−m)·(0.7·xgb8 + 0.3·cat3) + m·mlp8
비중은 B1을 둘로 나눠(rng 11) 한쪽에서 고르고 다른 쪽에서 평가 (실험 8과 같은 교차 선택). B2 미사용.
비교 기준: xgb8 단독(실험 9), V7eq(xgb3·cat3·mlp3, 0.7/0.3/0.2).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gnoesj_features import log  # noqa: E402
from sean237333_candeval import cand_pairs  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

GRID = np.round(np.arange(0, 0.71, 0.1), 2)
MDIR = OUTPUT_DIR / "sean237333_V6_exp11"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xgb", default="exp9")
    args = ap.parse_args()
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    H, den = {}, np.zeros(len(B1))
    for o in (42, 1, 2):
        u, i, _ = cand_pairs(o, A, np.sort(B1))
        z = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}.npz")
        x3 = np.mean([z[f"xgb{j}"] for j in range(3)], axis=0)
        c3 = np.mean([z[f"cat{j}"] for j in range(2)], axis=0)
        x8 = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}_exp9_f8.npy") if args.xgb == "exp9" else             np.load(OUTPUT_DIR / "sean237333_V6_exp14" / f"predB1_o{o}.npy")
        m3, m8 = np.load(MDIR / f"predB1_o{o}_mlp3.npy"), np.load(MDIR / f"predB1_o{o}_mlp8.npy")
        assert len(u) == len(x8) == len(m8), "후보 순서 불일치"
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        C = {"xgb8": x8, "V7eq": 0.8 * (0.7 * x3 + 0.3 * c3) + 0.2 * m3}
        for m in GRID:
            C[f"X+M {m:g}"] = (1 - m) * x8 + m * m8
            C[f"XC+M {m:g}"] = (1 - m) * (0.7 * x8 + 0.3 * c3) + m * m8
        for k, v in C.items():
            H[k] = H.get(k, 0) + hits(u, i, v, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
    rc = {k: h.sum() / den.sum() for k, h in H.items()}
    log("== B1 × 3 fold, 신경망 비중별 Recall@20")
    for fam in ("X+M", "XC+M"):
        log(f"  {fam:5s} " + " ".join(f"{m:g}:{rc[f'{fam} {m:g}']:.5f}" for m in GRID))
    half = np.random.default_rng(11).random(len(B1)) < 0.5
    out = {}
    for fam in ("X+M", "XC+M"):
        pick = {}
        for nm, mm in (("앞", half), ("뒤", ~half)):
            pick[nm] = max(GRID, key=lambda m: H[f"{fam} {m:g}"][mm].sum() / den[mm].sum())
        h_cv = np.where(half, H[f"{fam} {pick['뒤']:g}"], H[f"{fam} {pick['앞']:g}"])
        out[fam] = h_cv
        log(f"  {fam} 교차 선택: 앞 절반이 고른 m={pick['앞']:g}, 뒤 절반이 고른 m={pick['뒤']:g} → {h_cv.sum() / den.sum():.5f}")
        paired(f"{fam} 교차 선택 − xgb8", h_cv, H["xgb8"], den)
        paired(f"{fam} 교차 선택 − V7eq", h_cv, H["V7eq"], den)
    paired("XC+M 교차 − X+M 교차 (CatBoost 유무)", out["XC+M"], out["X+M"], den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_exp11b{'' if args.xgb == 'exp9' else '_' + args.xgb}.npz", B1=B1, den=den, xm_cv=out["X+M"], xcm_cv=out["XC+M"],
             xgb8=H["xgb8"], v7eq=H["V7eq"])
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
