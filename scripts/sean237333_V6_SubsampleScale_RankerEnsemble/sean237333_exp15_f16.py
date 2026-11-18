"""실험 15 (최상윤) — 학습 fold 16개(오답 20% 표본) × FREEDOM feature: 랭커 학습·로컬 평가.

데이터: sean237333_fold16.py가 만든 표본 파일 (fold 42·1·2·3~15, A 유저 쪽). 확률 보정 p = r·p'/(r·p' + 1 − p'), r = 0.2.
조기 종료: A 유저 중 10%(VAL_SEED 2027)를 모든 fold의 학습에서 빼고, 그 유저의 fold 42 표본 행으로 판단
           (권영훈 V8은 평가 유저로 조기 종료 — 여기서는 평가 유저 정보를 쓰지 않음).
모델 (A 유저 학습):
  xgb16  : XGBoost, 98 feature                   — 권영훈 V8과 같은 축(학습 데이터만 확대)의 내 환경 재현
  xgbF16 : XGBoost, 98 + FREEDOM 3 feature
  mlp16  : 신경망(권영훈 방식), 98 feature
  mlpF16 : 신경망, 98 + FREEDOM 3 feature
평가: B1 × fold 42·1·2 B 절반 (전체 후보). 기준: 실험 14 xgbF(fold 8개), 실험 9 xgb8, 실험 14 혼합(xgbF + mlp8 교차 선택 0.08309).
혼합 비중은 B1 반분 교차 선택 (B2 미사용).

    python .../sean237333_exp15_f16.py
"""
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

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, NEG_RATE, sub_path  # noqa: E402
from sean237333_local import SEEDS, hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
EVAL_FOLDS = (42, 1, 2)
VAL_SEED = 2027
MAX_ROUNDS, ES = 6000, 200
MDIR = OUTPUT_DIR / "sean237333_V6_exp15"
GRID = np.round(np.arange(0, 0.71, 0.1), 2)


def calibrate(p, r=NEG_RATE):
    p = np.asarray(p, np.float64)
    return (r * p / (r * p + 1 - p)).astype(np.float32)


class SubIter(xgb.DataIter):
    def __init__(self, paths, feats, drop_users, eval_users):
        self.paths, self.feats, self.drop, self.eval_users, self.i = paths, feats, drop_users, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        uu = F["user_id"].to_numpy()
        assert not np.isin(uu, self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        F = F[~np.isin(uu, self.drop)]
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def train_xgb(name, paths, feats, val_users, usB):
    d = MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    models, dtr, dva = [], None, None
    for sd in SEEDS:
        q = d / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
            nt = int((d / f"seed{sd}.trees").read_text())
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(SubIter(paths, feats, val_users, usB), max_bin=R.XGB_PARAMS["max_bin"])
                V = pd.read_pickle(paths[0])
                V = V[np.isin(V["user_id"].to_numpy(), val_users)]
                dva = xgb.QuantileDMatrix(V[feats].to_numpy(np.float32), label=V["y"].to_numpy(np.float32), ref=dtr)
                log(f"  [{name}] 학습 {dtr.num_row():,}행 x {len(feats)}열, 조기 종료용 {len(V):,}행 ({time.time() - t:.0f}s)")
                del V
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, MAX_ROUNDS, evals=[(dva, "val")],
                          early_stopping_rounds=ES, verbose_eval=False)
            nt = m.best_iteration + 1
            m.save_model(q)
            (d / f"seed{sd}.trees").write_text(str(nt))
            log(f"  [{name}] seed {sd}: 트리 {nt}개 (검증 AUC {m.best_score:.5f}, {time.time() - t:.0f}s)")
        models.append((m, nt))
    del dtr, dva
    return models


def train_mlp(name, paths, feats, val_users):
    d = MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    if not (all((d / f"s{s}.pt").exists() for s in NN.MLP_SEEDS) and (d / "prep.pkl").exists()):
        smp = []
        for q in paths:
            F = pd.read_pickle(q)
            F = F[~np.isin(F["user_id"].to_numpy(), val_users)]
            smp.append(F[feats].sample(min(150_000, len(F)), random_state=0))
            del F
        prep = NN.Prep().fit(pd.concat(smp).to_numpy(np.float32))
        pd.to_pickle(prep, d / "prep.pkl")
        del smp
        Xs, ys, Xv, yv = [], [], None, None
        for j, q in enumerate(paths):
            F = pd.read_pickle(q)
            mv = np.isin(F["user_id"].to_numpy(), val_users)
            if j == 0:
                Xv, yv = prep.transform(F.loc[mv, feats].to_numpy(np.float32)), F.loc[mv, "y"].to_numpy(np.int8)
            Xs.append(prep.transform(F.loc[~mv, feats].to_numpy(np.float32)))
            ys.append(F.loc[~mv, "y"].to_numpy(np.int8))
            del F
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        del Xs, ys
        log(f"  [{name}] 학습 {len(Xtr):,}행, 조기 종료용 {len(Xv):,}행")
        for s in NN.MLP_SEEDS:
            t = time.time()
            m, ep = NN.fit(Xtr, ytr, Xv, yv, s)
            torch.save(m.state_dict(), d / f"s{s}.pt")
            (d / f"s{s}.epochs").write_text(str(ep))
            log(f"  [{name}] seed {s}: 에폭 {ep} ({time.time() - t:.0f}s)")
        del Xtr, ytr, Xv, yv
    return NN.load_models(d)


def cross(H, den, fam, B1):
    half = np.random.default_rng(11).random(len(B1)) < 0.5
    pick = {nm: max(GRID, key=lambda m: H[f"{fam} {m:g}"][mm].sum() / den[mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
    h = np.where(half, H[f"{fam} {pick['뒤']:g}"], H[f"{fam} {pick['앞']:g}"])
    log(f"  {fam} 교차 선택: 앞 m={pick['앞']:g}, 뒤 m={pick['뒤']:g} → {h.sum() / den.sum():.5f}")
    return h


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    paths = [sub_path(o, 0) for o in ALL_FOLDS]
    assert all(p.exists() for p in paths), "표본 파일이 없음 — sean237333_fold16.py 먼저"
    feats0 = R.feats_of(pd.read_pickle(paths[0]).iloc[:5].drop(columns=E14.NEW), "raw")
    featsF = feats0 + E14.NEW
    X16 = train_xgb("xgb16", paths, feats0, val_users, usB)
    XF16 = train_xgb("xgbF16", paths, featsF, val_users, usB)
    M16 = train_mlp("mlp16", paths, feats0, val_users)
    MF16 = train_mlp("mlpF16", paths, featsF, val_users)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")

    train = load_train()
    H, den = {}, np.zeros(len(B1))
    for o in EVAL_FOLDS:
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        FB = E14.add_feats(FB, E14.fold_embed(o, train, None, None))
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        P = {}
        P["xgb16"] = calibrate(np.mean([R.predict(m, FB, feats0, nt) for m, nt in X16], axis=0))
        P["xgbF16"] = calibrate(np.mean([R.predict(m, FB, featsF, nt) for m, nt in XF16], axis=0))
        for nm, (prep, ms), fs in (("mlp16", M16, feats0), ("mlpF16", MF16, featsF)):
            P[nm] = calibrate(NN.predict(ms, prep.transform(FB[fs].to_numpy(np.float32))))
        P["xgbF8"] = np.load(E14.EDIR / f"predB1_o{o}.npy")
        P["xgb8"] = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}_exp9_f8.npy")
        P["mlp8"] = np.load(NN.MDIR / f"predB1_o{o}_mlp8.npy")
        for k, v in P.items():
            np.save(MDIR / f"predB1_o{o}_{k}.npy", v)
        C = dict(P)
        for m in GRID:
            C[f"xgbF16+mlp16 {m:g}"] = (1 - m) * P["xgbF16"] + m * P["mlp16"]
            C[f"xgbF16+mlpF16 {m:g}"] = (1 - m) * P["xgbF16"] + m * P["mlpF16"]
            C[f"xgb16+mlp16 {m:g}"] = (1 - m) * P["xgb16"] + m * P["mlp16"]
        for k, v in C.items():
            H[k] = H.get(k, 0) + hits(u, i, v, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
        del FB
    rc = {k: h.sum() / den.sum() for k, h in H.items()}
    log("== B1 × 3 fold 단독 Recall@20")
    for k in ("xgb8", "xgbF8", "mlp8", "xgb16", "xgbF16", "mlp16", "mlpF16"):
        log(f"  {k:8s} {rc[k]:.5f}")
    for fam in ("xgbF16+mlp16", "xgbF16+mlpF16", "xgb16+mlp16"):
        log(f"  {fam:14s} " + " ".join(f"{m:g}:{rc[f'{fam} {m:g}']:.5f}" for m in GRID))
    log("== 짝 비교")
    paired("xgb16 − xgb8 (학습 fold 8→16, FREEDOM 없음)", H["xgb16"], H["xgb8"], den)
    paired("xgbF16 − xgbF8 (학습 fold 8→16, FREEDOM 있음)", H["xgbF16"], H["xgbF8"], den)
    paired("xgbF16 − xgb16 (fold 16개에서 FREEDOM 효과)", H["xgbF16"], H["xgb16"], den)
    paired("mlpF16 − mlp16 (신경망 FREEDOM 효과)", H["mlpF16"], H["mlp16"], den)
    hc = {fam: cross(H, den, fam, B1) for fam in ("xgbF16+mlp16", "xgbF16+mlpF16", "xgb16+mlp16")}
    z = np.load(OUTPUT_DIR / "sean237333_hits3f_exp11b_exp14.npz")
    assert np.array_equal(z["B1"], B1)
    for fam, h in hc.items():
        paired(f"{fam} 교차 − xgbF8+mlp8 교차(실험 14 최고)", h, z["xm_cv"], den)
    paired("xgbF16+mlp16 교차 − xgb16+mlp16 교차 (fold 16 혼합에서 FREEDOM 효과)", hc["xgbF16+mlp16"], hc["xgb16+mlp16"], den)
    paired("xgbF16+mlp16 교차 − V7eq", hc["xgbF16+mlp16"], z["v7eq"], den)
    np.savez(OUTPUT_DIR / "sean237333_hits3f_exp15.npz", B1=B1, den=den,
             **{k.replace(" ", "_").replace("+", "p"): v for k, v in H.items()},
             **{f"cv_{k.replace('+', 'p')}": v for k, v in hc.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
