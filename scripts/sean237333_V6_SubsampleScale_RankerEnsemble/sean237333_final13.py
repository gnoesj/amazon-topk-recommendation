"""제출 파일 V10 (최상윤) — 세 번째 시스템: V9 + L3AE-Qwen 후보 + 추가 feature 묶음 + 신경망 재학습 (실험 23·24). 일반 방법론
(순서 정보는 V9와 같은 기존 5개 feature만).

랭커 (모두 확률 보정 r=0.2, 혼합 (1 − wm)·XGBoost + wm·신경망):
  모델 A = 실험 23 'all' XGBoost + 실험 24 mlpXall (A 유저 × fold 16개, 기존 + 새 후보)
  모델 B = B 유저 × fold 16개 같은 방식 (조기 종료는 B 유저 내부 10%)
Q : test 후보(기존 + L3AE-Qwen 새 후보, 전체 train 관측 이력) → 순위·FREEDOM(V8 test 임베딩)·추가 feature → 분위 매핑
    (기준: fold 42 B 유저 3,000명의 같은 feature 표본) → 모델 A·B 평균. 메모리 때문에 test 절반을 유저 둘로 나눠 처리.
P : 서브샘플 8개(분할 시드 42·1·2·3~7) 유저 절반 교차 적합 (A 유저 행 ← 모델 B, B 유저 행 ← 모델 A), 후보가 아니면 0점,
    숨김 10%(y==1) 제외. 최종 = 0.5·Q + 0.5·P.

    python .../sean237333_final13.py --wm 0.4
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as FT  # noqa: E402
import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
import sean237333_exp23_sys3 as X23  # noqa: E402
import sean237333_xfeat as XF  # noqa: E402
from features import BIT  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_sys3_build import BIT_L3, new_b_path, train_path  # noqa: E402
from sean237333_sys3_sub_build import new_a_path, train_b_path  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
P_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
W_P = 0.5
OLD_BIT = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]


def side_paths(side):
    return [(train_path if side == 0 else train_b_path)(o) for o in ALL_FOLDS]


class It(xgb.DataIter):
    def __init__(self, paths, feats, drop, eval_users):
        self.paths, self.feats, self.drop, self.eval_users, self.i = paths, feats, drop, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        uu = F["user_id"].to_numpy()
        assert not np.isin(uu, self.eval_users).any(), "다른 절반 유저가 학습에 포함됨"
        F = F[~np.isin(uu, self.drop)]
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def xgb_side(name, side, feats, val, other):
    if side == 0:
        return X23.train(name, feats, True, val, other)       # 실험 23 모델 그대로 (같은 검증 유저)
    d = X23.MDIR / f"{name}_B"
    d.mkdir(parents=True, exist_ok=True)
    paths = side_paths(1)
    models, dtr, dva = [], None, None
    for sd in (42, 43, 44):
        q = d / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
            nt = int((d / f"seed{sd}.trees").read_text())
        else:
            if dtr is None:
                dtr = xgb.QuantileDMatrix(It(paths, feats, val, other), max_bin=R.XGB_PARAMS["max_bin"])
                V = pd.read_pickle(paths[0])
                V = V[np.isin(V["user_id"].to_numpy(), val)]
                dva = xgb.QuantileDMatrix(V[feats].to_numpy(np.float32), label=V["y"].to_numpy(np.float32), ref=dtr)
                del V
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, X15.MAX_ROUNDS, evals=[(dva, "val")],
                          early_stopping_rounds=X15.ES, verbose_eval=False)
            nt = m.best_iteration + 1
            m.save_model(q)
            (d / f"seed{sd}.trees").write_text(str(nt))
            log(f"  [{name}_B] seed {sd}: 트리 {nt}개 (검증 AUC {m.best_score:.5f}, {time.time() - t:.0f}s)")
        models.append((m, nt))
    del dtr, dva
    return models


def mlp_side(name, side, feats, val):
    d = X23.MDIR / (name if side == 0 else f"{name}_B")
    if not (all((d / f"s{s}.pt").exists() for s in NN.MLP_SEEDS) and (d / "prep.pkl").exists()):
        d.mkdir(parents=True, exist_ok=True)
        paths = side_paths(side)
        smp = []
        for q in paths:
            F = pd.read_pickle(q)
            F = F[~np.isin(F["user_id"].to_numpy(), val)]
            smp.append(F[feats].sample(min(150_000, len(F)), random_state=0))
            del F
        prep = NN.Prep().fit(pd.concat(smp).to_numpy(np.float32))
        pd.to_pickle(prep, d / "prep.pkl")
        Xs, ys, Xv, yv = [], [], None, None
        for j, q in enumerate(paths):
            F = pd.read_pickle(q)
            mv = np.isin(F["user_id"].to_numpy(), val)
            if j == 0:
                Xv, yv = prep.transform(F.loc[mv, feats].to_numpy(np.float32)), F.loc[mv, "y"].to_numpy(np.int8)
            Xs.append(prep.transform(F.loc[~mv, feats].to_numpy(np.float32)))
            ys.append(F.loc[~mv, "y"].to_numpy(np.int8))
            del F
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        del Xs, ys
        for s in NN.MLP_SEEDS:
            t = time.time()
            m, ep = NN.fit(Xtr, ytr, Xv, yv, s)
            torch.save(m.state_dict(), d / f"s{s}.pt")
            log(f"  [{d.name}] seed {s}: 에폭 {ep} ({time.time() - t:.0f}s)")
        del Xtr, ytr, Xv, yv
        torch.cuda.empty_cache()
    return NN.load_models(d)


def build(base, new, emb, cx):
    """기존 후보 + 새 후보 → 순위·FREEDOM·추가 feature."""
    F = pd.concat([base, new[base.columns.intersection(new.columns)]], ignore_index=True)
    F = FT.add_rank_features(F, R.RANKED)
    F = E14.add_feats(F, emb)
    return XF.add_xfeats(F, cx, BIT_L3)


def blend(F, xm, mm, fx, fm, wm):
    px = X15.calibrate(np.mean([R.predict(m, F, fx, nt) for m, nt in xm], axis=0))
    prep, ms = mm
    pm = X15.calibrate(NN.predict(ms, prep.transform(F[fm].to_numpy(np.float32))))
    return ((1 - wm) * px + wm * pm).astype(np.float32)


def frame(F, pred):
    return pd.DataFrame({"pred": pred, "old": ((F["src"].to_numpy() & OLD_BIT) != 0).astype(np.int8)}, index=R._key(F))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", type=float, default=0.4)
    args = ap.parse_args()
    name = f"sean237333_V10_sys3_all_mlpXall{args.wm:g}_w0.5"
    odir = OUTPUT_DIR / f"sean237333_V10_sys3_{args.wm:g}"
    odir.mkdir(exist_ok=True)
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    Bu = np.setdiff1d(test_users, A)
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    fx = fm = feats0 + E14.NEW + X23.CONDS["all"][1]
    vA = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    vB = np.random.default_rng(X15.VAL_SEED).choice(np.sort(Bu), len(Bu) // 10, replace=False)
    xA, xB = xgb_side("all", 0, fx, vA, Bu), xgb_side("all", 1, fx, vB, A)
    mA, mB = mlp_side("mlpXall", 0, fm, vA), mlp_side("mlpXall", 1, fm, vB)
    log(f"랭커 준비 ({time.time() - t0:.0f}s)")
    st = XF.Static()

    qpath = odir / "Q.pkl"
    if qpath.exists():
        Q = pd.read_pickle(qpath)
    else:
        # 분위 매핑 기준: fold 42 B 유저 3,000명 (기존 + 새 후보, 같은 feature)
        tr42 = split_per_user(train, seed=42)[0]
        ru = np.random.default_rng(0).choice(Bu, 3000, replace=False)
        base = pd.read_pickle(R.halves(42, None, A)[1])
        base = base[np.isin(base["user_id"].to_numpy(), ru)]
        nb = pd.read_pickle(new_b_path(42))
        ref = build(base, nb[np.isin(nb["user_id"].to_numpy(), ru)], E14.fold_embed(42, train, None, None), XF.Ctx(tr42, st))
        cols = [c for c in fx if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols].sample(min(1_500_000, len(ref)), random_state=0)
        del base, nb
        cxT = XF.Ctx(train, st)
        embT = torch.load(OUTPUT_DIR / "sean237333_V8" / "freedom_test.pt", weights_only=False)
        newT = pd.read_pickle(new_a_path(None))
        parts = []
        for half in R.halves(None, None, A):
            Fh = pd.read_pickle(half)
            us = np.unique(Fh["user_id"].to_numpy())
            for grp in np.array_split(us, 2):
                Ft = build(Fh[np.isin(Fh["user_id"].to_numpy(), grp)], newT[np.isin(newT["user_id"].to_numpy(), grp)], embT, cxT)
                R.qmap(Ft, ref, cols)
                p = 0.5 * blend(Ft, xA, mA, fx, fm, args.wm) + 0.5 * blend(Ft, xB, mB, fx, fm, args.wm)
                parts.append(frame(Ft, p))
                log(f"  Q 조각: {len(Ft):,}행 (새 후보 {int(Ft['l3q_new'].sum()):,}) ({time.time() - t0:.0f}s)")
                del Ft
            del Fh
        Q = pd.concat(parts)
        pd.to_pickle(Q, qpath)
        del parts, ref, cxT, newT
    log(f"Q: {len(Q):,}행, test top-20 새 출처 {R._share_old(Q.index.to_numpy() // 100000, Q['pred'].to_numpy(), Q['old'].to_numpy()) * 100:.2f}%")

    acc = None
    for s in P_FOLDS:
        ppath = odir / f"P{s}.pkl"
        t = time.time()
        if ppath.exists():
            Ps = pd.read_pickle(ppath)
        else:
            tr = split_per_user(train, seed=s)[0]
            cx, emb = XF.Ctx(tr, st), E14.fold_embed(s, train, None, None)
            parts = []
            for side, (xm, mm), npath in ((0, (xB, mB), new_a_path(s)), (1, (xA, mA), new_b_path(s))):   # A 유저 행 ← 모델 B
                Fh = pd.read_pickle(R.halves(s, None, A)[side])
                N = pd.read_pickle(npath)
                us = np.unique(Fh["user_id"].to_numpy())
                for grp in np.array_split(us, 2):
                    F = build(Fh[np.isin(Fh["user_id"].to_numpy(), grp)], N[np.isin(N["user_id"].to_numpy(), grp)], emb, cx)
                    F = F[F["y"] == 0].reset_index(drop=True)
                    parts.append(frame(F, blend(F, xm, mm, fx, fm, args.wm)))
                    del F
                del Fh, N
            Ps = pd.concat(parts)
            pd.to_pickle(Ps, ppath)
            del cx
        log(f"P_{s}: {len(Ps):,}행 ({time.time() - t:.0f}s)")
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
    for ref_name, pat, base_dir in (("내 V9 (0.08328)", "*sean237333_V9_*.csv", sub), ("권영훈 V8 (0.08252)", "ref_kwonyeonghun_V8.csv", OUTPUT_DIR)):
        rp = sorted(base_dir.glob(pat))
        if rp:
            b = pd.read_csv(rp[-1]).set_index("user_id")["item_id"].str.split()
            log(f"  {ref_name}와 유저당 top-20 겹침 {np.mean([len(set(a[x]) & set(b[x])) for x in a.index]):.2f}/20")


if __name__ == "__main__":
    main()
