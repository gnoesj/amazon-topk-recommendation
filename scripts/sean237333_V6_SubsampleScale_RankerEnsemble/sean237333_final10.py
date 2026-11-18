"""제출 파일 V8 (최상윤) — XGBoost(fold 8개 + FREEDOM feature 3개) + 신경망(권영훈 V7 방식, fold 8개), V4 제출 방식.

랭커 (유저 절반마다 따로 학습 — 서브샘플 P의 교차 적합용)
  xgbF : XGBoost, 98 feature + FREEDOM feature 3개(fr_s·fr_rank·fr_rpct), 1,800 rounds, 시드 42·43·44
         모델 A = 실험 14 모델 그대로(A 유저 × fold 8개), 모델 B = B 유저 × 같은 8개 fold (같은 설정으로 새로 학습)
  mlp  : 신경망(분위 변환 입력, 512-256-128, 시드 5), 98 feature (FREEDOM feature 없음 — 로컬 검증한 구성 그대로)
         모델 A = 실험 11 mlp8 그대로, 모델 B = B 유저 × fold 8개 (조기 종료는 B 유저 내부 10%)
  혼합 : 0.65·xgbF + 0.35·mlp (실험 11b --xgb exp14: 교차 선택에서 두 절반이 0.3·0.4를 고름 → 가운데 0.35)
FREEDOM: 제출용은 전체 train으로 학습(실험 14와 같은 설정, 90 에폭), 서브샘플 8개는 실험 14의 fold별 임베딩 그대로.
Q : test feature(이력 100%) + FREEDOM feature를 분위 매핑으로 학습 분포에 맞춘 뒤 모델 A·B 평균.
P : 서브샘플 8개(분할 시드 42·1·2·3~7) 평균, 유저 절반 교차 적합(A 유저 행 ← 모델 B, B 유저 행 ← 모델 A),
    서브샘플에서 후보가 아니면 0점, 숨김 10%(y==1) 제외 — V4·V7과 같음.
최종 = 0.5·Q + 0.5·P.

    python .../sean237333_final10.py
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
import sean237333_freedom as FR  # noqa: E402
from features import BIT  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import ROUNDS, SEEDS  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep  # 실험 11을 직접 실행해 저장한 prep.pkl은 __main__.Prep으로 기록돼 있음

FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
W_P, W_MLP = 0.5, 0.35
NAME = "sean237333_V8_xgbF_mlp0.35_w0.5"
ODIR = OUTPUT_DIR / "sean237333_V8"
OLD_BIT = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]


def pos_paths(A, side):
    out = []
    for o in FOLDS:
        half = R.halves(o, None, A)[side]
        R.load_train_part(half)
        out.append(half.with_name(half.stem + "pos.pkl"))
    return out


def xgb_side(A, side, embs, feats):
    if side == 0:
        d = E14.EDIR
    else:
        d = ODIR / "xgbF_B"
        d.mkdir(parents=True, exist_ok=True)
    models, dtr = [], None
    for sd in SEEDS:
        q = d / f"xgb_seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            assert side == 1, "모델 A(실험 14)가 없음"
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(E14.PartIterNew(pos_paths(A, 1), [embs[o] for o in FOLDS], feats, A),
                                          max_bin=R.XGB_PARAMS["max_bin"])  # eval_users=A: A 유저가 섞이면 중단
                log(f"  [xgbF B] 학습 행렬 {dtr.num_row():,}행 ({time.time() - t:.0f}s)")
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
            log(f"  [xgbF B] seed {sd} 학습 ({time.time() - t:.0f}s)")
        models.append(m)
    del dtr
    return models


def mlp_side(A, side, feats0):
    """side 0 = 실험 11 mlp8 (A 유저). side 1 = 같은 방식으로 B 유저 학습 (조기 종료는 B 유저 내부 10%)."""
    if side == 0:
        return NN.load_models(NN.MDIR / "mlp8")
    d = ODIR / "mlp8_B"
    d.mkdir(parents=True, exist_ok=True)
    if not (all((d / f"s{s}.pt").exists() for s in NN.MLP_SEEDS) and (d / "prep.pkl").exists()):
        B = np.setdiff1d(load_test_users(), A)
        val = np.random.default_rng(NN.VAL_SEED).choice(np.sort(B), len(B) // 10, replace=False)
        paths = pos_paths(A, 1)
        smp = []
        for q in paths:
            F = pd.read_pickle(q)
            assert not np.isin(F["user_id"].unique(), A).any(), "A 유저가 B 학습 파일에 있음"
            F = F[~np.isin(F["user_id"].to_numpy(), val)]
            smp.append(F[feats0].sample(min(400_000, len(F)), random_state=0))
            del F
        prep = NN.Prep().fit(pd.concat(smp).to_numpy(np.float32))
        pd.to_pickle(prep, d / "prep.pkl")
        del smp
        Xs, ys, Xv, yv = [], [], None, None
        for o, q in zip(FOLDS, paths):
            F = pd.read_pickle(q)
            mv = np.isin(F["user_id"].to_numpy(), val)
            if o == 42:
                Xv, yv = prep.transform(F.loc[mv, feats0].to_numpy(np.float32)), F.loc[mv, "y"].to_numpy(np.int8)
            Xs.append(prep.transform(F.loc[~mv, feats0].to_numpy(np.float32)))
            ys.append(F.loc[~mv, "y"].to_numpy(np.int8))
            del F
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        del Xs, ys
        log(f"  [mlp B] 학습 {len(Xtr):,}행, 조기 종료용 {len(Xv):,}행")
        for s in NN.MLP_SEEDS:
            t = time.time()
            m, ep = NN.fit(Xtr, ytr, Xv, yv, s)
            torch.save(m.state_dict(), d / f"s{s}.pt")
            (d / f"s{s}.epochs").write_text(str(ep))
            log(f"  [mlp B] seed {s}: 에폭 {ep} ({time.time() - t:.0f}s)")
        del Xtr, ytr, Xv, yv
    return NN.load_models(d)


def blend_predict(F, xm, mm, feats, feats0):
    """F에 FREEDOM feature가 붙어 있어야 함. (1−W_MLP)·xgbF + W_MLP·mlp."""
    px = np.mean([R.predict(m, F, feats, ROUNDS) for m in xm], axis=0)
    prep, ms = mm
    pm = NN.predict(ms, prep.transform(F[feats0].to_numpy(np.float32)))
    return ((1 - W_MLP) * px + W_MLP * pm).astype(np.float32)


def frame(F, pred):
    return pd.DataFrame({"pred": pred, "old": ((F["src"].to_numpy() & OLD_BIT) != 0).astype(np.int8)}, index=R._key(F))


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    ODIR.mkdir(exist_ok=True)
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    embs = {o: E14.fold_embed(o, train, None, None) for o in FOLDS}   # 실험 14에서 저장된 것 (없으면 오류)
    feats0 = R.feats_of(pd.read_pickle(pos_paths(A, 0)[0]).iloc[:5], "raw")
    feats = feats0 + E14.NEW
    xA, xB = xgb_side(A, 0, embs, feats), xgb_side(A, 1, embs, feats)
    mA, mB = mlp_side(A, 0, feats0), mlp_side(A, 1, feats0)
    log(f"랭커 준비 ({time.time() - t0:.0f}s)")

    # 제출용 FREEDOM (전체 train)
    pT = ODIR / "freedom_test.pt"
    if not pT.exists():
        M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
        E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
        graphs, Et = FR.item_graphs(M, E_st)
        t = time.time()
        U, I = E14.train_freedom(train, graphs, Et)
        seen = train.groupby("user_id")["item_id"].apply(np.array)
        torch.save({"U": U.half().cpu(), "I": I.half().cpu(),
                    "seen_u": np.repeat(seen.index.to_numpy(), seen.str.len()), "seen_i": np.concatenate(seen.to_numpy())}, pT)
        log(f"  FREEDOM 전체 train 학습 ({time.time() - t:.0f}s)")
        del graphs, Et, U, I
        torch.cuda.empty_cache()
    embT = torch.load(pT, weights_only=False)

    qpath = ODIR / "Q.pkl"
    if qpath.exists():
        Q = pd.read_pickle(qpath)
    else:
        ref = pd.read_pickle(R.halves(42, None, A)[1]).sample(1_500_000, random_state=0)
        ref = E14.add_feats(ref, embs[42])
        cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for half in R.halves(None, None, A):
            Ft = E14.add_feats(R.load(half), embT)
            R.qmap(Ft, ref, cols)
            p = 0.5 * blend_predict(Ft, xA, mA, feats, feats0) + 0.5 * blend_predict(Ft, xB, mB, feats, feats0)
            parts.append(frame(Ft, p))
            del Ft
        Q = pd.concat(parts)
        pd.to_pickle(Q, qpath)
        del ref, parts
    log(f"Q: {len(Q):,}행, test top-20 새 출처 {R._share_old(Q.index.to_numpy() // 100000, Q['pred'].to_numpy(), Q['old'].to_numpy()) * 100:.2f}% ({time.time() - t0:.0f}s)")

    acc = None
    for s in FOLDS:
        ppath = ODIR / f"P{s}.pkl"
        t = time.time()
        if ppath.exists():
            Ps = pd.read_pickle(ppath)
        else:
            parts = []
            for side, (xm, mm) in ((0, (xB, mB)), (1, (xA, mA))):   # A 유저 행 ← 모델 B, B 유저 행 ← 모델 A
                F = R.load(R.halves(s, None, A)[side])
                F = E14.add_feats(F[F["y"] == 0].reset_index(drop=True), embs[s])
                parts.append(frame(F, blend_predict(F, xm, mm, feats, feats0)))
                del F
            Ps = pd.concat(parts)
            pd.to_pickle(Ps, ppath)
        log(f"P_{s}: test top-20 새 출처 {R._share_old(Ps.index.to_numpy() // 100000, Ps['pred'].to_numpy(), Ps['old'].to_numpy()) * 100:.2f}% ({time.time() - t:.0f}s)")
        acc = Ps if acc is None else pd.concat([acc, Ps]).groupby(level=0).agg(pred=("pred", "sum"), old=("old", "max"))
        del Ps
    acc["pred"] /= len(FOLDS)
    log(f"P (서브샘플 {len(FOLDS)}개 평균): test top-20 새 출처 "
        f"{R._share_old(acc.index.to_numpy() // 100000, acc['pred'].to_numpy(), acc['old'].to_numpy()) * 100:.2f}%")

    Mx = Q.join(acc, how="outer", lsuffix="_q", rsuffix="_p")
    q, pp = Mx["pred_q"].fillna(0).to_numpy(), Mx["pred_p"].fillna(0).to_numpy()
    old = np.maximum(Mx["old_q"].fillna(0).to_numpy(), Mx["old_p"].fillna(0).to_numpy()).astype(np.int8)
    u, i = Mx.index.to_numpy() // 100000, Mx.index.to_numpy() % 100000
    pred = (1 - W_P) * q + W_P * pp
    log(f"최종 w={W_P}: test top-20 새 출처 {R._share_old(u, pred, old) * 100:.2f}% → {NAME}")
    path = save_submission(R.top_k(u, i, pred), test_users, NAME, seen=user_item_sets(train))
    log(f"저장: {path} ({time.time() - t0:.0f}s)")
    for ref_name, ref_path in (("V7(내 제출, 0.08148)", sorted((OUTPUT_DIR.parent / "submissions").glob("*sean237333_V7_f8*.csv"))),
                               ("V7(권영훈, 0.08170)", sorted((OUTPUT_DIR.parent / "submissions").glob("*kwonyeonghun_V7*.csv")))):
        if ref_path:
            a = pd.read_csv(path).set_index("user_id")["item_id"].str.split()
            b = pd.read_csv(ref_path[-1]).set_index("user_id")["item_id"].str.split()
            ov = np.mean([len(set(a[x]) & set(b[x])) for x in a.index])
            log(f"  {ref_name}와 유저당 top-20 겹침 {ov:.2f}/20")


if __name__ == "__main__":
    main()
