"""[V13 3단계] 확인 실험 — FREEDOM-R 상위 50을 후보에 더하면 오르는가 (fold 3개 XGBoost) — 담당: kwonyeonghun (권영훈)

V12에서 검증된 판정 방식(analysis/l3cand_gate.py와 같음): 같은 fold 결과에서 나눈 두 갈래를 XGBoost(시드 2개)로 비교.
  v12 갈래 = V12 후보, V12 특징 102개      v13 갈래 = + FREEDOM-R 출처 후보, + s_frr·frr_rank (104개)
  학습 = fold 42·1·2 A 유저 표본, 조기 종료 = fold 42 B 표본(그 갈래), 평가 = fold 42 B 유저 전체 후보 (분모 = 전체 정답)
판정(미리 정함): v13 − v12 ≥ +0.6% 이면 통과 (gate.json의 go). 통과하지 못하면 run_v13.py가 여기서 멈춘다.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v13cfg as C  # noqa: E402
import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

SEEDS = (42, 43)


def eval_hits(E, mdir, feats, usB, gt, rate):
    import xgboost as xgb

    p = np.zeros(len(E))
    for s in SEEDS:
        m = xgb.Booster()
        m.load_model(mdir / f"xgb_s{s}.json")
        nt = int((mdir / f"xgb_s{s}.trees").read_text())
        for a in range(0, len(E), 2_000_000):
            d = xgb.DMatrix(E.iloc[a:a + 2_000_000][feats].to_numpy(np.float32), feature_names=list(feats))
            p[a:a + 2_000_000] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), rate)
    rec = R.top_k(E["user_id"].to_numpy(), E["item_id"].to_numpy(), p)
    return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float), int(E["y"].sum())


def main():
    t0 = time.time()
    _, va = split_per_user(load_train(), seed=C.EVAL_FOLD)
    gt = gt_from_df(va)
    _, _, B = C.users_AB()
    usB = np.array([x for x in B if x in gt])
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    ngt = sum(len(gt[x]) for x in usB)
    allf = R.feats_of(pd.read_pickle(C.sub_path(C.EVAL_FOLD, "A", "v13")).iloc[:5], "raw")
    H = {}
    for arm in C.ARMS:
        feats = C.feats_for(allf, arm)
        mdir = C.OUT / "gate" / arm
        mdir.mkdir(parents=True, exist_ok=True)
        MF.train_xgb(mdir, [C.sub_path(o, "A", arm) for o in C.GATE_FOLDS], feats, SEEDS, C.sub_path(C.EVAL_FOLD, "B", arm))
        E = pd.read_pickle(C.eval_path(arm))
        H[arm], cover = eval_hits(E, mdir, feats, usB, gt, MF.NEG_RATE)
        del E
        log(f"  {arm}: 특징 {len(feats)}개, 후보 안 정답 {cover:,}/{ngt:,} ({cover / ngt:.1%}), Recall@20 {H[arm].sum() / den.sum():.5f}")
    R.paired("v13 − v12 (FREEDOM-R 후보·특징 추가, XGBoost fold 3개)", H["v13"], H["v12"], den)
    rel = H["v13"].sum() / H["v12"].sum() - 1
    dec = {"rel_gain": rel, "threshold": C.GATE_MIN, "go": bool(rel >= C.GATE_MIN),
           "recall_v12": H["v12"].sum() / den.sum(), "recall_v13": H["v13"].sum() / den.sum()}
    (C.OUT / "gate.json").write_text(json.dumps(dec, indent=1))
    log(f"판정: {dec} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
