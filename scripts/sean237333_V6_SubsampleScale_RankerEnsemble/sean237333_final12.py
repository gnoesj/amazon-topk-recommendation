"""제출 파일 V10 (최상윤) — V9 + 두 번째 FREEDOM(d128) feature. 일반 방법론 개선 (순서 정보는 V9와 같은 기존 5개만).

V9(final11)와 다른 점: XGBoost 입력에 d128 FREEDOM feature 3개(fr2_s·fr2_rank·fr2_rpct)를 더함 (실험 19·20).
  모델 A = 실험 20 xgbF16fr2 (A 유저 × fold 16개), 모델 B = B 유저 × fold 16개 같은 방식 (조기 종료는 B 유저 내부 10%)
  신경망은 V9와 같은 mlp16 (A·B), 확률 보정 r=0.2, 혼합 (1 − wm)·XGBoost + wm·신경망
Q : test feature + 기존 FREEDOM(V8과 같은 전체 train 임베딩) + d128 FREEDOM(전체 train) → 분위 매핑 → 모델 A·B 평균
P : 서브샘플 8개(분할 시드 42·1·2·3~7) 유저 절반 교차 적합, 각 fold의 기존·d128 FREEDOM 임베딩. 최종 0.5·Q + 0.5·P.

    python .../sean237333_final12.py --wm 0.4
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
import sean237333_exp19_frvar as X19  # noqa: E402
import sean237333_exp20_f16fr2 as X20  # noqa: E402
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
VAR, MODE = "d128", "add"


def side_val(A, side):
    own = np.setdiff1d(load_test_users(), A) if side == 1 else A
    other = A if side == 1 else np.setdiff1d(load_test_users(), A)
    return np.random.default_rng(X15.VAL_SEED).choice(np.sort(own), len(own) // 10, replace=False), other


def blend(F, xm, mm, fx, fm, wm):
    px = X15.calibrate(np.mean([R.predict(m, F, fx, nt) for m, nt in xm], axis=0))
    prep, ms = mm
    pm = X15.calibrate(NN.predict(ms, prep.transform(F[fm].to_numpy(np.float32))))
    return ((1 - wm) * px + wm * pm).astype(np.float32)


def frame(F, pred):
    return pd.DataFrame({"pred": pred, "old": ((F["src"].to_numpy() & OLD_BIT) != 0).astype(np.int8)}, index=R._key(F))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", type=float, required=True)
    args = ap.parse_args()
    name = f"sean237333_V10_xgbF16fr2_mlp16{args.wm:g}_w0.5"
    odir = OUTPUT_DIR / f"sean237333_V10_mlp16{args.wm:g}"
    odir.mkdir(exist_ok=True)
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    fm, fx = X20.feats_for(MODE)
    xname = f"xgbF16fr2_{VAR}_{MODE}"
    xA = X20.train_xgb(xname, 0, VAR, MODE, fx, *side_val(A, 0))
    xB = X20.train_xgb(f"{xname}_B", 1, VAR, MODE, fx, *side_val(A, 1))
    mA = NN.load_models(X15.MDIR / "mlp16")
    mB = NN.load_models(X15.MDIR / "mlp16_B")
    log(f"랭커 준비: {xname} + mlp16 (비중 {args.wm}) ({time.time() - t0:.0f}s)")

    embT = torch.load(OUTPUT_DIR / "sean237333_V8" / "freedom_test.pt", weights_only=False)
    embT2 = torch.load(X19.MDIR / f"emb_{VAR}" / "freedom_test.pt", weights_only=False)
    qpath = odir / "Q.pkl"
    if qpath.exists():
        Q = pd.read_pickle(qpath)
    else:
        ref = pd.read_pickle(R.halves(42, None, A)[1]).sample(1_500_000, random_state=0)
        ref = X19.featurize(ref, E14.fold_embed(42, train, None, None), X19.var_embed(VAR, 42, train, None, None, {}, 90), MODE)
        cols = [c for c in fx if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for half in R.halves(None, None, A):
            Ft = X19.featurize(R.load(half), embT, embT2, MODE)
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
            emb, emb2 = E14.fold_embed(s, train, None, None), X19.var_embed(VAR, s, train, None, None, {}, 90)
            parts = []
            for side, (xm, mm) in ((0, (xB, mB)), (1, (xA, mA))):   # A 유저 행 ← 모델 B, B 유저 행 ← 모델 A
                F = R.load(R.halves(s, None, A)[side])
                F = X19.featurize(F[F["y"] == 0].reset_index(drop=True), emb, emb2, MODE)
                parts.append(frame(F, blend(F, xm, mm, fx, fm, args.wm)))
                del F
            Ps = pd.concat(parts)
            pd.to_pickle(Ps, ppath)
        log(f"P_{s}: test top-20 새 출처 {R._share_old(Ps.index.to_numpy() // 100000, Ps['pred'].to_numpy(), Ps['old'].to_numpy()) * 100:.2f}% ({time.time() - t:.0f}s)")
        acc = Ps if acc is None else pd.concat([acc, Ps]).groupby(level=0).agg(pred=("pred", "sum"), old=("old", "max"))
        del Ps
    acc["pred"] /= len(P_FOLDS)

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
    for ref_name, pat, base in (("내 V9 (0.08328)", "*sean237333_V9_*.csv", sub), ("권영훈 V8 (0.08252)", "ref_kwonyeonghun_V8.csv", OUTPUT_DIR)):
        ref_path = sorted(base.glob(pat))
        if ref_path:
            b = pd.read_csv(ref_path[-1]).set_index("user_id")["item_id"].str.split()
            log(f"  {ref_name}와 유저당 top-20 겹침 {np.mean([len(set(a[x]) & set(b[x])) for x in a.index]):.2f}/20")


if __name__ == "__main__":
    main()
