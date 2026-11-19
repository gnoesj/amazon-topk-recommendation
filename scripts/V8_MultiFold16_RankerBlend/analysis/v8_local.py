"""V8 설계 근거 — 학습 fold를 3개 → 16개로 늘리면 (오답 행 20% 표본) 3종 랭커와 혼합이 얼마나 좋아지는가.

V3~V7 로컬 비교와 같은 방식입니다: 학습 = 각 fold의 A 유저 중 정답이 후보에 있는 유저, 평가 = fold 42의 B 유저 (18,022명).
조기 종료는 fold 42 B 유저를 학습과 같은 비율로 표본한 것으로 합니다 (오답 비율이 같아야 손실을 비교할 수 있음).
비교 기준은 V6·V7의 로컬 예측입니다 (outputs/V6_local, V7_local: fold 3개, 오답 전부). 같은 B 유저 후보에 대한 짝 비교입니다.

    python scripts/V8_MultiFold16_RankerBlend/analysis/v8_local.py
"""
import sys
import time

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

D6, D7, D = OUTPUT_DIR / "V6_local", OUTPUT_DIR / "V7_local", OUTPUT_DIR / "V8_local"
SEEDS2, MLP_SEEDS = (42, 43), (42, 43, 44, 45, 46)  # V6·V7 로컬과 같은 시드 수


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}")


def main():
    D.mkdir(exist_ok=True)
    R.XGB_PARAMS["eta"] = 0.03
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)

    # 1) 학습 데이터: fold 16개의 A 유저 (오답 20% 표본), 조기 종료: fold 42 B 유저 (같은 비율 표본)
    paths = [MF.sub_file(R.halves(o, None, A)[0]) for o in MF.TRAIN_FOLDS]
    hb = R.halves(SEED, None, A)[1]
    dva = MF.sub_file(hb)
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    log(f"학습 fold {len(paths)}개 (A 유저, 오답 {MF.NEG_RATE:.0%} 표본). 행 수는 아래 학습 로그에 표시")

    # 2) 3종 랭커 학습 (이미 있으면 건너뜀)
    MF.train_xgb(D, paths, feats, SEEDS2, dva)
    MF.train_cat(D, paths, feats, SEEDS2, 1.0, dva)
    MF.train_mlp(D, paths, feats, MLP_SEEDS, dva)

    # 3) B 유저 예측 (V6·V7과 같은 후보·같은 순서), 표본 비율만큼 확률 보정
    u, i = np.load(D6 / "ob_ui.npy")
    if not (D / "pred8.npz").exists():
        t = time.time()
        OB = R.load(hb)
        assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
        M = MF.Models(D, SEEDS2, SEEDS2, MLP_SEEDS, MF.NEG_RATE, MF.NEG_RATE, MF.NEG_RATE)
        np.savez(D / "pred8.npz", **M.predict(OB, feats))
        del OB, M
        log(f"B 유저 {len(u):,}행 예측 ({time.time() - t:.0f}s)")
    p8 = dict(np.load(D / "pred8.npz"))
    p7 = {"xgb": np.mean([np.load(D6 / f"pred_xgb_s{s}.npy") for s in SEEDS2], axis=0),
          "cat": np.mean([np.load(D6 / f"pred_cat_s{s}.npy") for s in SEEDS2], axis=0),
          "mlp": np.mean([np.load(D7 / f"pred_mlp_s{s}.npy") for s in MLP_SEEDS], axis=0)}

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)

    def rc(h):
        return h.sum() / den.sum()

    # 4) 비교: 모델 종류별, 혼합
    log("== fold 3개 (V6·V7 로컬) vs fold 16개 (V8), fold 42 B 유저")
    H7, H8 = {}, {}
    for k in ("xgb", "cat", "mlp"):
        H7[k], H8[k] = hits(p7[k]), hits(p8[k])
        log(f"  {k}: {rc(H7[k]):.5f} → {rc(H8[k]):.5f}")
        R.paired(f"{k} fold 16개 − fold 3개", H8[k], H7[k], den)
    H7["blend"], H8["blend"] = hits(MF.blend(p7)), hits(MF.blend(p8))
    log(f"  혼합 (XGBoost·CatBoost·신경망, V7 비중): V7 {rc(H7['blend']):.5f} → V8 {rc(H8['blend']):.5f}")
    R.paired("V8 혼합 − V7 혼합", H8["blend"], H7["blend"], den)
    log("  (참고) V8 모델에서 혼합 비중별: " + ", ".join(
        f"cat {c:g}·mlp {m:g} {rc(hits(MF.blend(p8, c, m))):.5f}" for c, m in ((0, 0), (0.3, 0), (0.3, 0.1), (0.3, 0.2), (0.3, 0.3))))
    np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_V8_blend.npy", np.stack([usB, H8["blend"], den]))


if __name__ == "__main__":
    main()
