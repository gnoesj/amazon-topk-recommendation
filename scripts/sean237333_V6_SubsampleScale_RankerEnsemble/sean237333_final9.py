"""제출 파일 V7 (최상윤) — 실험 9(학습 fold 8개) 랭커 + V4 제출 방식 (분위 매핑 Q + 서브샘플 평균 P).

랭커 (XGBoost, V4와 같은 설정, 1,800 rounds, 시드 42·43·44)
  모델 A: A 유저 × fold 42·1·2·3·4·5·6·7 (실험 9에서 학습·로컬 검증한 모델 그대로)
  모델 B: B 유저 × 같은 8개 fold (같은 설정으로 새로 학습)
Q : test feature(이력 100%)를 분위 매핑으로 학습 분포에 맞춘 뒤 모델 A·B 6개 평균 (V4와 같은 기준 표본·방식)
P : 서브샘플 8개(분할 시드 42·1·2·3~7, 이력 90% feature)의 예측 평균. 8개 모두 학습에 쓴 분할이므로
    유저 절반 교차 적합: A 유저 행은 모델 B로, B 유저 행은 모델 A로 예측 (학습에 쓴 행을 예측하지 않음).
    서브샘플에서 후보가 아니면 0점, 그 서브샘플의 숨김 10%(y==1, 전체 train에선 이미 산 상품)는 제외 — V4와 같음.
최종 = 0.5·Q + 0.5·P (V4 w=0.5와 같음). CatBoost는 넣지 않음 (누수 없는 로컬 평가에서 이득 없음, 실험 8).

    python .../sean237333_final9.py
"""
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
from features import BIT  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp9_folds import PartIter  # noqa: E402
from sean237333_local import ROUNDS, SEEDS  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
W_P = 0.5
NAME = "sean237333_V7_f8_w0.5_raw"


def half_models(A, side):
    """side 0 = A 유저 모델 (실험 9), 1 = B 유저 모델."""
    mdir = OUTPUT_DIR / ("sean237333_V6_exp9_f8" if side == 0 else "sean237333_V7_f8_B")
    mdir.mkdir(exist_ok=True)
    paths = []
    for o in FOLDS:
        half = R.halves(o, None, A)[side]
        R.load_train_part(half)
        paths.append(half.with_name(half.stem + "pos.pkl"))
    models, dtr = [], None
    for sd in SEEDS:
        q = mdir / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            if dtr is None:
                other = np.array([], np.int64)  # 반대편 유저가 섞이지 않았는지 검사
                F0 = pd.read_pickle(paths[0])
                other_side = np.isin(F0["user_id"].unique(), A)
                assert other_side.all() if side == 0 else (~other_side).all(), "유저 절반이 섞임"
                del F0, other
                t = time.time()
                dtr = xgb.QuantileDMatrix(PartIter(paths, R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw"),
                                                   np.array([], np.int64)), max_bin=R.XGB_PARAMS["max_bin"])
                log(f"  [{'AB'[side]}] 학습 행렬 {dtr.num_row():,}행 ({time.time() - t:.0f}s)")
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
            log(f"  [{'AB'[side]}] seed {sd} 학습 ({time.time() - t:.0f}s)")
        models.append(m)
    log(f"  모델 {'AB'[side]} 준비 ({len(models)}개)")
    return models


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    old_bit = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]
    mA, mB = half_models(A, 0), half_models(A, 1)
    feats = R.feats_of(pd.read_pickle(R.halves(42, None, A)[0].with_name("kwonyeonghun_F9_o42_Apos.pkl")).iloc[:5], "raw")

    qpath = OUTPUT_DIR / "sean237333_V7_Q_raw.pkl"
    if qpath.exists():
        Q = pd.read_pickle(qpath)
    else:
        ref = pd.read_pickle(R.halves(42, None, A)[1]).sample(1_500_000, random_state=0)  # V4와 같은 기준 표본
        cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for half in R.halves(None, None, A):
            Ft = R.load(half)
            R.qmap(Ft, ref, cols)
            parts.append(pd.DataFrame({"pred": np.mean([R.predict(m, Ft, feats, ROUNDS) for m in mA + mB], axis=0)
                                       .astype(np.float32), "old": ((Ft["src"].to_numpy() & old_bit) != 0).astype(np.int8)},
                                      index=R._key(Ft)))
            del Ft
        Q = pd.concat(parts)
        pd.to_pickle(Q, qpath)
        del ref, parts
    log(f"Q: {len(Q):,}행, test top-20 새 출처 {R._share_old(Q.index.to_numpy() // 100000, Q['pred'].to_numpy(), Q['old'].to_numpy()) * 100:.2f}% ({time.time() - t0:.0f}s)")

    acc = None
    for s in FOLDS:
        ppath = OUTPUT_DIR / f"sean237333_V7_P{s}_raw.pkl"
        t = time.time()
        if ppath.exists():
            Ps = pd.read_pickle(ppath)
        else:
            pa, pb = R.halves(s, None, A)
            Ps = pd.concat([R._predict_frame([pa], mB, feats, ROUNDS, old_bit, drop_seen=True),   # A 유저 ← 모델 B
                            R._predict_frame([pb], mA, feats, ROUNDS, old_bit, drop_seen=True)])  # B 유저 ← 모델 A
            pd.to_pickle(Ps, ppath)
        log(f"P_{s} (유저 절반 교차 적합): test top-20 새 출처 "
            f"{R._share_old(Ps.index.to_numpy() // 100000, Ps['pred'].to_numpy(), Ps['old'].to_numpy()) * 100:.2f}% ({time.time() - t:.0f}s)")
        acc = Ps if acc is None else pd.concat([acc, Ps]).groupby(level=0).agg(pred=("pred", "sum"), old=("old", "max"))
        del Ps
    acc["pred"] /= len(FOLDS)
    P = acc
    log(f"P (서브샘플 {len(FOLDS)}개 평균): test top-20 새 출처 "
        f"{R._share_old(P.index.to_numpy() // 100000, P['pred'].to_numpy(), P['old'].to_numpy()) * 100:.2f}%")

    M = Q.join(P, how="outer", lsuffix="_q", rsuffix="_p")
    q, pp = M["pred_q"].fillna(0).to_numpy(), M["pred_p"].fillna(0).to_numpy()
    old = np.maximum(M["old_q"].fillna(0).to_numpy(), M["old_p"].fillna(0).to_numpy()).astype(np.int8)
    u, i = M.index.to_numpy() // 100000, M.index.to_numpy() % 100000
    pred = (1 - W_P) * q + W_P * pp
    log(f"mix w={W_P}: test top-20 새 출처 {R._share_old(u, pred, old) * 100:.2f}% → {NAME}")
    path = save_submission(R.top_k(u, i, pred), test_users, NAME, seen=user_item_sets(train))
    log(f"저장: {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
