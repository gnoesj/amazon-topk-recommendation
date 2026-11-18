"""제출 파일 V9 (최상윤) — 학습 fold 16개(오답 20% 표본) + FREEDOM feature + 신경망, V4 제출 방식.

실험 15에서 로컬 검증한 구성을 그대로 씀 (--xgb, --mlp, --wm으로 지정).
랭커는 유저 절반마다 따로 학습 (서브샘플 P 교차 적합용):
  모델 A = 실험 15 모델 그대로 (A 유저 × fold 16개), 모델 B = B 유저 × fold 16개 (같은 설정, 조기 종료는 B 유저 내부 10%)
  모든 예측은 확률 보정 p = r·p'/(r·p' + 1 − p'), r = 0.2
  혼합: (1 − wm)·XGBoost + wm·신경망
Q : test feature(이력 100%) + FREEDOM feature(전체 train으로 학습, V8 제출과 같은 임베딩) → 분위 매핑 → 모델 A·B 평균
P : 서브샘플 8개(분할 시드 42·1·2·3~7 — 원본 절반 파일이 남아 있는 fold) 평균. 유저 절반 교차 적합(A 유저 행 ← 모델 B,
    B 유저 행 ← 모델 A)이라 모델이 학습한 유저의 행을 다시 예측하지 않음. 후보가 아니면 0점, 숨김 10%(y==1) 제외.
최종 = 0.5·Q + 0.5·P.

    python .../sean237333_final11.py --xgb xgbF16 --mlp mlp16 --wm 0.3
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
from features import BIT  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
P_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
W_P = 0.5
OLD_BIT = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]


def side_models(kind, name, side, A, feats):
    """kind: 'xgb' | 'mlp'. side 0 = 실험 15 모델, side 1 = B 유저로 같은 방식 학습."""
    paths = [sub_path(o, side) for o in ALL_FOLDS]
    other = A if side == 1 else np.setdiff1d(load_test_users(), A)
    own = np.setdiff1d(load_test_users(), A) if side == 1 else A
    val = np.random.default_rng(X15.VAL_SEED).choice(np.sort(own), len(own) // 10, replace=False)
    nm = name if side == 0 else f"{name}_B"
    if kind == "xgb":
        return X15.train_xgb(nm, paths, feats, val, other)
    return X15.train_mlp(nm, paths, feats, val)


def blend(F, xm, mm, fx, fm, wm):
    px = X15.calibrate(np.mean([R.predict(m, F, fx, nt) for m, nt in xm], axis=0))
    prep, ms = mm
    pm = X15.calibrate(NN.predict(ms, prep.transform(F[fm].to_numpy(np.float32))))
    return ((1 - wm) * px + wm * pm).astype(np.float32)


def frame(F, pred):
    return pd.DataFrame({"pred": pred, "old": ((F["src"].to_numpy() & OLD_BIT) != 0).astype(np.int8)}, index=R._key(F))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xgb", default="xgbF16", choices=["xgbF16", "xgb16"])
    ap.add_argument("--mlp", default="mlp16", choices=["mlp16", "mlpF16"])
    ap.add_argument("--wm", type=float, required=True)
    args = ap.parse_args()
    name = f"sean237333_V9_{args.xgb}_{args.mlp}{args.wm:g}_w0.5"
    odir = OUTPUT_DIR / f"sean237333_V9_{args.xgb}_{args.mlp}{args.wm:g}"
    odir.mkdir(exist_ok=True)
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    featsF = feats0 + E14.NEW
    fx = featsF if args.xgb == "xgbF16" else feats0
    fm = featsF if args.mlp == "mlpF16" else feats0
    xA, xB = side_models("xgb", args.xgb, 0, A, fx), side_models("xgb", args.xgb, 1, A, fx)
    mA, mB = side_models("mlp", args.mlp, 0, A, fm), side_models("mlp", args.mlp, 1, A, fm)
    log(f"랭커 준비: {args.xgb} + {args.mlp} (비중 {args.wm}) ({time.time() - t0:.0f}s)")

    embT = torch.load(OUTPUT_DIR / "sean237333_V8" / "freedom_test.pt", weights_only=False)
    qpath = odir / "Q.pkl"
    if qpath.exists():
        Q = pd.read_pickle(qpath)
    else:
        ref = pd.read_pickle(R.halves(42, None, A)[1]).sample(1_500_000, random_state=0)
        ref = E14.add_feats(ref, E14.fold_embed(42, train, None, None))
        cols = [c for c in featsF if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for half in R.halves(None, None, A):
            Ft = E14.add_feats(R.load(half), embT)
            R.qmap(Ft, ref, cols)
            p = 0.5 * blend(Ft, xA, mA, fx, fm, args.wm) + 0.5 * blend(Ft, xB, mB, fx, fm, args.wm)
            parts.append(frame(Ft, p))
            del Ft
        Q = pd.concat(parts)
        pd.to_pickle(Q, qpath)
        del ref, parts
    log(f"Q: {len(Q):,}행, test top-20 새 출처 {R._share_old(Q.index.to_numpy() // 100000, Q['pred'].to_numpy(), Q['old'].to_numpy()) * 100:.2f}% ({time.time() - t0:.0f}s)")

    acc = None
    for s in P_FOLDS:
        ppath = odir / f"P{s}.pkl"
        t = time.time()
        if ppath.exists():
            Ps = pd.read_pickle(ppath)
        else:
            emb = E14.fold_embed(s, train, None, None)
            parts = []
            for side, (xm, mm) in ((0, (xB, mB)), (1, (xA, mA))):   # A 유저 행 ← 모델 B, B 유저 행 ← 모델 A
                F = R.load(R.halves(s, None, A)[side])
                F = E14.add_feats(F[F["y"] == 0].reset_index(drop=True), emb)
                parts.append(frame(F, blend(F, xm, mm, fx, fm, args.wm)))
                del F
            Ps = pd.concat(parts)
            pd.to_pickle(Ps, ppath)
        log(f"P_{s}: test top-20 새 출처 {R._share_old(Ps.index.to_numpy() // 100000, Ps['pred'].to_numpy(), Ps['old'].to_numpy()) * 100:.2f}% ({time.time() - t:.0f}s)")
        acc = Ps if acc is None else pd.concat([acc, Ps]).groupby(level=0).agg(pred=("pred", "sum"), old=("old", "max"))
        del Ps
    acc["pred"] /= len(P_FOLDS)
    log(f"P (서브샘플 {len(P_FOLDS)}개 평균): test top-20 새 출처 "
        f"{R._share_old(acc.index.to_numpy() // 100000, acc['pred'].to_numpy(), acc['old'].to_numpy()) * 100:.2f}%")

    Mx = Q.join(acc, how="outer", lsuffix="_q", rsuffix="_p")
    q, pp = Mx["pred_q"].fillna(0).to_numpy(), Mx["pred_p"].fillna(0).to_numpy()
    old = np.maximum(Mx["old_q"].fillna(0).to_numpy(), Mx["old_p"].fillna(0).to_numpy()).astype(np.int8)
    u, i = Mx.index.to_numpy() // 100000, Mx.index.to_numpy() % 100000
    pred = (1 - W_P) * q + W_P * pp
    log(f"최종 w={W_P}: test top-20 새 출처 {R._share_old(u, pred, old) * 100:.2f}% → {name}")
    path = save_submission(R.top_k(u, i, pred), test_users, name, seen=user_item_sets(train))
    log(f"저장: {path} ({time.time() - t0:.0f}s)")
    a = pd.read_csv(path).set_index("user_id")["item_id"].str.split()
    sub = OUTPUT_DIR.parent / "submissions"
    for ref_name, pat, base in (("내 V7 (0.08148)", "*sean237333_V7_f8*.csv", sub), ("내 V8", "*sean237333_V8_*.csv", sub),
                                ("권영훈 V8 (0.08252)", "ref_kwonyeonghun_V8.csv", OUTPUT_DIR)):
        ref_path = sorted(base.glob(pat))
        if ref_path:
            b = pd.read_csv(ref_path[-1]).set_index("user_id")["item_id"].str.split()
            log(f"  {ref_name}와 유저당 top-20 겹침 {np.mean([len(set(a[x]) & set(b[x])) for x in a.index]):.2f}/20")


if __name__ == "__main__":
    main()
