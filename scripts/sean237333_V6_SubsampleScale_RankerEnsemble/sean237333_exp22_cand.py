"""실험 22 (최상윤) — d128 FREEDOM 후보 추가, V9 조건(fold 16개)에서 직접 검증. 일반 방법론 (순서 정보 무관).

데이터: sean237333_frc16.py (학습 표본 F16c = 기존 + d128 새 후보 상위 100, A 정답 유저, 오답 20%; 평가용 새 후보 행 FRd).
조건 (--set):
  cand    : 기존 98 + 기존 FREEDOM 3 + fr_new, 새 후보 = d128 상위 50 중 기존 후보 밖
  candfr2 : 위 + d128 FREEDOM 점수 3개 (fr2_*)
학습: 실험 15와 같음 (A 유저 × fold 16개, 확률 보정 r=0.2, 조기 종료 A 내부 10%, AUC, 최대 6,000, 정체 200).
평가: B1 × fold 42·1·2 (+ 독립 3·4·5), 후보 = 기존 + d128 새 후보 상위 50, 순위 feature는 합친 후보 안에서 다시 계산.
  기준: V9 구성 — xgbF16 + mlp16 (기존 후보). 신경망 mlp16은 다시 학습하지 않고 합친 후보에 적용 (순위 feature만 바뀜).
  기록: 단독 XGBoost, 혼합(비중 B1 반분 교차 선택), 신경망 비중별 곡선, top-20 적중 이동(새 후보 적중 / 기존 적중 탈락).

    python .../sean237333_exp22_cand.py --set cand
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
import sean237333_exp19_frvar as X19  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_frc16 import BIT_D50, BIT_D100, f16c_path, frd_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
MDIR = OUTPUT_DIR / "sean237333_V6_exp22"


def keep50(F):
    s = F["src"].to_numpy().astype(np.int64)
    return ((s & BIT_D100) == 0) | ((s & BIT_D50) != 0)


class It(xgb.DataIter):
    def __init__(self, feats, drop, eval_users):
        self.feats, self.drop, self.eval_users, self.i = feats, drop, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(ALL_FOLDS):
            return 0
        F = pd.read_pickle(f16c_path(ALL_FOLDS[self.i]))
        uu = F["user_id"].to_numpy()
        assert not np.isin(uu, self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        F = F[keep50(F) & ~np.isin(uu, self.drop)]
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def train(name, feats, val_users, usB):
    d = MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    models, dtr, dva = [], None, None
    for sd in (42, 43, 44):
        q = d / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
            nt = int((d / f"seed{sd}.trees").read_text())
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(It(feats, val_users, usB), max_bin=R.XGB_PARAMS["max_bin"])
                V = pd.read_pickle(f16c_path(ALL_FOLDS[0]))
                V = V[keep50(V) & np.isin(V["user_id"].to_numpy(), val_users)]
                dva = xgb.QuantileDMatrix(V[feats].to_numpy(np.float32), label=V["y"].to_numpy(np.float32), ref=dtr)
                log(f"  [{name}] 학습 {dtr.num_row():,}행 x {len(feats)}열, 조기 종료용 {len(V):,}행 ({time.time() - t:.0f}s)")
                del V
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, X15.MAX_ROUNDS, evals=[(dva, "val")],
                          early_stopping_rounds=X15.ES, verbose_eval=False)
            nt = m.best_iteration + 1
            m.save_model(q)
            (d / f"seed{sd}.trees").write_text(str(nt))
            log(f"  [{name}] seed {sd}: 트리 {nt}개 (검증 AUC {m.best_score:.5f}, {time.time() - t:.0f}s)")
        models.append((m, nt))
    del dtr, dva
    return models


def eval_frame(o, A, B1, train_df):
    """B1: 기존 후보(원본 B 절반) + d128 새 후보 상위 50 → 순위·FREEDOM feature, fr_new. 기존 행이 앞쪽 같은 순서."""
    F = pd.read_pickle(R.halves(o, None, A)[1])
    F = F[np.isin(F["user_id"].to_numpy(), B1)]
    N = pd.read_pickle(frd_path(o))
    N = N[np.isin(N["user_id"].to_numpy(), B1) & ((N["src"].to_numpy().astype(np.int64) & BIT_D50) != 0)]
    n_old = len(F)
    F = pd.concat([F, N[F.columns.intersection(N.columns)]], ignore_index=True)
    F = FT.add_rank_features(F, R.RANKED)
    F = X19.featurize(F, E14.fold_embed(o, train_df, None, None), X19.var_embed("d128", o, train_df, None, None, {}, 90), "add")
    F["fr_new"] = ((F["src"].to_numpy().astype(np.int64) & (BIT_D50 | BIT_D100)) != 0).astype(np.float32)
    return F, n_old


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="cand", choices=["cand", "candfr2"])
    ap.add_argument("--indep", action="store_true")
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    featsF = feats0 + E14.NEW
    feats = featsF + ["fr_new"] + (X19.NEW2 if args.set == "candfr2" else [])
    XM = train(f"xgb_{args.set}", feats, val_users, usB)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")
    train_df = load_train()
    mlp = NN.load_models(X15.MDIR / "mlp16")
    base_x = None
    if args.indep:
        base_x = []
        for sd in (42, 43, 44):
            m = xgb.Booster()
            m.load_model(X15.MDIR / "xgbF16" / f"seed{sd}.json")
            base_x.append((m, int((X15.MDIR / "xgbF16" / f"seed{sd}.trees").read_text())))
    res = {}
    for o in (42, 1, 2) + ((3, 4, 5) if args.indep else ()):
        t = time.time()
        F, n_old = eval_frame(o, A, B1, train_df)
        gt = gt_from_df(split_per_user(train_df, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        px = X15.calibrate(np.mean([R.predict(m, F, feats, nt) for m, nt in XM], axis=0))
        pm = X15.calibrate(NN.predict(mlp[1], mlp[0].transform(F[feats0].to_numpy(np.float32))))
        if o in (42, 1, 2):
            bx = np.load(X15.MDIR / f"predB1_o{o}_xgbF16.npy")
            bm = np.load(X15.MDIR / f"predB1_o{o}_mlp16.npy")
            assert len(bx) == n_old
        else:
            Fo = R.load(R.halves(o, None, A)[1])
            Fo = E14.add_feats(Fo[np.isin(Fo["user_id"].to_numpy(), B1)].reset_index(drop=True), E14.fold_embed(o, train_df, None, None))
            bx = X15.calibrate(np.mean([R.predict(m, Fo, featsF, nt) for m, nt in base_x], axis=0))
            bm = X15.calibrate(NN.predict(mlp[1], mlp[0].transform(Fo[feats0].to_numpy(np.float32))))
            del Fo
        uo, io = u[:n_old], i[:n_old]
        grp = "주" if o in (42, 1, 2) else "독립"
        r = res.setdefault(grp, {"den": np.zeros(len(B1)), "gain": 0, "loss": 0, "newhit": 0})
        r["den"] += dd
        C = {"xgb 새": (u, i, px), "xgb V9": (uo, io, bx)}
        for m in X15.GRID:
            C[f"새 {m:g}"] = (u, i, (1 - m) * px + m * pm)
            C[f"V9 {m:g}"] = (uo, io, (1 - m) * bx + m * bm)
        for k, (uu, ii, pp) in C.items():
            r[k] = r.get(k, 0) + hits(uu, ii, pp, gt1, B1)
        # 적중 이동 (혼합 m=0.4 기준)
        rn = R.top_k(u, i, 0.6 * px + 0.4 * pm)
        rb = R.top_k(uo, io, 0.6 * bx + 0.4 * bm)
        newset = set(zip(u[n_old:].tolist(), i[n_old:].tolist()))
        for x in B1:
            a_, b_ = set(rn.get(int(x), [])) & gt1[x], set(rb.get(int(x), [])) & gt1[x]
            r["gain"] += len(a_ - b_)
            r["loss"] += len(b_ - a_)
            r["newhit"] += sum((int(x), it) in newset for it in a_)
        log(f"  fold {o}: 새 후보 {len(F) - n_old:,}행 ({(len(F) - n_old) / len(B1):.1f}개/유저) | xgb 새 {r['xgb 새'].sum() / r['den'].sum():.5f} vs V9 xgbF16 "
            f"{r['xgb V9'].sum() / r['den'].sum():.5f} (누적) ({time.time() - t:.0f}s)")
        del F
    half = np.random.default_rng(11).random(len(B1)) < 0.5

    def cross(r, prefix):
        keys = [f"{prefix} {m:g}" for m in X15.GRID]
        pick = {nm: max(keys, key=lambda k: r[k][mm].sum() / r["den"][mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
        return np.where(half, r[pick["뒤"]], r[pick["앞"]]), pick

    for grp, r in res.items():
        den = r["den"]
        log(f"== [{grp} fold] XGBoost 단독: {args.set} {r['xgb 새'].sum() / den.sum():.5f} vs V9 xgbF16 {r['xgb V9'].sum() / den.sum():.5f}")
        paired(f"[{grp}] xgb {args.set} − xgbF16", r["xgb 새"], r["xgb V9"], den)
        log(f"  신경망 비중별 — 새: " + " ".join(f"{m:g}:{r[f'새 {m:g}'].sum() / den.sum():.5f}" for m in X15.GRID))
        log(f"  신경망 비중별 — V9: " + " ".join(f"{m:g}:{r[f'V9 {m:g}'].sum() / den.sum():.5f}" for m in X15.GRID))
        hn, pn = cross(r, "새")
        hb, pb = cross(r, "V9")
        log(f"  교차 선택: 새 {pn} → {hn.sum() / den.sum():.5f}, V9 {pb} → {hb.sum() / den.sum():.5f}")
        paired(f"[{grp}] 혼합 {args.set} 교차 − V9 교차", hn, hb, den)
        mean_n = np.mean([r[f"새 {m:g}"].sum() for m in (0.2, 0.3, 0.4, 0.5, 0.6)]) / den.sum()
        mean_b = np.mean([r[f"V9 {m:g}"].sum() for m in (0.2, 0.3, 0.4, 0.5, 0.6)]) / den.sum()
        log(f"  신경망 비중 0.2~0.6 평균: 새 {mean_n:.5f} vs V9 {mean_b:.5f} ({(mean_n / mean_b - 1) * 100:+.2f}%)")
        log(f"  top-20 적중 이동(m=0.4): 새로 맞힘 {r['gain']:,} (그중 새 후보 {r['newhit']:,}), 잃음 {r['loss']:,}, 순 {r['gain'] - r['loss']:+,}")
    np.savez(OUTPUT_DIR / f"sean237333_hits_exp22_{args.set}.npz", B1=B1,
             **{f"{g}_{k.replace(' ', '_')}": v for g, r in res.items() for k, v in r.items() if isinstance(v, np.ndarray)})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
