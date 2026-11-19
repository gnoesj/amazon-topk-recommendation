"""[V10] 제출 파일 — V9 제출 방식 그대로, FREEDOM 특징을 쓰기로 한 랭커만 새로 학습·예측 — 담당: kwonyeonghun (권영훈)

analysis/v10_local.py의 결정(V10_local/decision.json)을 따른다:
  - F로 정한 랭커: 학습 fold 32개 x A·B 유저 표본(FREEDOM 특징 사본 …sub20f.pkl)으로 학습, 반복 수는 V10 로컬 결과에서 (V9과 같은 규칙)
  - 아닌 랭커: V9 제출 캐시(kwonyeonghun_V9_Q/P*_raw.pkl)의 예측을 그대로 사용 (같은 후보·같은 행)
  Q = test feature(+ 전체 train으로 학습한 FREEDOM) → 분위 매핑, P = 서브샘플 8개(분할 시드 16~23)의 y==0 행 → 예측 캐시까지.
  혼합(최종 0.5·Q + 0.5·P)과 제출 파일은 mix10.py가 새 프로세스에서 한다: 같은 프로세스에서 하면 앞 단계가 잡은 메모리 위에
  V9·V10 캐시를 더 올려 RAM 한계에 닿음 (11/19 19:04 커밋 47.9/49.5GB 관측).
go=False면 실행하지 않는다.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
from freedom_feats import free_ram_gb as free_ram  # noqa: E402
import nn_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402
from features import BIT, fold_path  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users  # noqa: E402

DL, DF, MD = OUTPUT_DIR / "V10_local", OUTPUT_DIR / "V10_freedom", OUTPUT_DIR / "V10_models"
XGB_SEEDS, CAT_SEEDS, MLP_SEEDS = (42, 43, 44), (42, 43), (42, 43, 44, 45, 46)
KEEP_CAT, KEEP_MLP = 0.25, 0.5  # V9 최종과 같은 메모리 설정
KEEP_XGB = 0.5  # [V10] XGBoost도 오답을 한 번 더 절반만: 64개 파일 전부(약 5,700만 행)로 학습 행렬을 만들면 RAM 31.6GB를 넘어
                #  디스크 페이지 파일로 밀려남(11/19 14:5x 프로세스 40.6GB 관측). 학습 행 수가 로컬(fold 32개 A 유저)과 같아짐
P_SUBS = list(range(16, 24))


def f_path(p):
    return p.with_name(p.stem + "f.pkl")


def xgb_stream(paths, feats, keep):
    """표본 파일을 하나씩 읽어 오답을 keep 비율만 남기고 숫자 배열로 넘기는 학습 행렬 (파일마다 같은 시드 → 두 번 읽어도 같은 행)."""
    import xgboost as xgb

    class Stream(xgb.DataIter):
        def __init__(self):
            self.i = 0
            super().__init__()

        def next(self, input_data):
            if self.i == len(paths):
                return False
            F = pd.read_pickle(paths[self.i])
            y = F["y"].to_numpy()
            m = (y == 1) | (np.random.default_rng(1000 + self.i).random(len(F)) < keep)
            input_data(data=F.loc[m, feats].to_numpy(np.float32), label=y[m], feature_names=list(feats))
            del F
            self.i += 1
            return True

        def reset(self):
            self.i = 0

    return xgb.QuantileDMatrix(Stream(), max_bin=R.XGB_PARAMS["max_bin"])


def counts(name, seeds, ext):
    return [int((DL / f"{name}_s{s}.{ext}").read_text()) for s in seeds]


def attach(F, npy):
    F["fr_s"], F["fr_rank"] = np.load(npy)
    return F


def main():
    t0 = time.time()
    dec = json.loads((DL / "decision.json").read_text())
    log(f"V10 로컬 결정: {dec}")
    if not dec["go"]:
        log("로컬 교차 평가가 V9보다 높지 않아 제출 파일을 만들지 않음")
        return
    kinds = [k for k in ("xgb", "cat", "mlp") if dec[k] == "F" and not (k == "cat" and dec["w_cat"] == 0)]  # 비중 0이면 학습 안 함
    MD.mkdir(exist_ok=True)
    tu = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(tu), len(tu) // 2, replace=False)
    paths = [f_path(q) for o in MF.TRAIN_FOLDS for q in MF.subs_of(o, A)]
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    xr = round(np.mean(counts("xgb", (42, 43), "trees")) * 1.2)
    cr = round(np.mean(counts("cat", (42, 43), "trees")) * 1.2)
    me = int(np.median(counts("mlp", MLP_SEEDS, "epochs")))
    log(f"FREEDOM 특징 랭커 {kinds}, 학습 파일 {len(paths)}개, feature {len(feats)}개. 반복 수: XGBoost {xr}, CatBoost {cr}, 신경망 에폭 {me}")
    todo = [s for s in XGB_SEEDS if "xgb" in kinds and not (MD / f"xgb_s{s}.json").exists()]
    if todo:
        t = time.time()
        R.KIND = "xgb"
        dtr = xgb_stream(paths, feats, KEEP_XGB)
        log(f"[xgb] 학습 행렬 {dtr.num_row():,}행 (오답 {KEEP_XGB:.0%}만 추가 표본, {time.time() - t:.0f}s), RAM 여유 {free_ram():.1f}GB")
        for s in todo:
            t = time.time()
            m, nt = R.fit(dtr, s, rounds=xr)
            m.save_model(MD / f"xgb_s{s}.json")
            (MD / f"xgb_s{s}.trees").write_text(str(int(nt)))
            log(f"[xgb] seed {s}: 트리 {nt}개 ({time.time() - t:.0f}s)")
        del dtr
    if "cat" in kinds:
        MF.train_cat(MD, paths, feats, CAT_SEEDS, keep_neg=KEEP_CAT, iters=cr)
    if "mlp" in kinds:
        MF.train_mlp(MD, paths, feats, MLP_SEEDS, epochs=me, keep_neg=KEEP_MLP)
    log(f"학습 완료 ({time.time() - t0:.0f}s), 여유 디스크 {shutil.disk_usage(MD).free / 1e9:.0f}GB, RAM 여유 {free_ram():.1f}GB")

    import xgboost as xgb
    from catboost import CatBoostClassifier

    xm = []
    for s in (XGB_SEEDS if "xgb" in kinds else ()):
        m = xgb.Booster()
        m.load_model(MD / f"xgb_s{s}.json")
        xm.append((m, int((MD / f"xgb_s{s}.trees").read_text())))
    cm = []
    for s in (CAT_SEEDS if "cat" in kinds else ()):
        m = CatBoostClassifier()
        m.load_model(str(MD / f"cat_s{s}.cbm"))
        cm.append(m)
    prep = pd.read_pickle(MD / "mlp_prep.pkl") if "mlp" in kinds else None
    mm = [NN.load(MD / f"mlp_s{s}.pt", prep.dim) for s in MLP_SEEDS] if "mlp" in kinds else []

    def predict(F, chunk=2_000_000):
        out = {k: np.zeros(len(F)) for k in kinds}
        for a in range(0, len(F), chunk):
            X = F.iloc[a:a + chunk][feats].to_numpy(np.float32)
            if xm:
                d = xgb.DMatrix(X, feature_names=list(feats))
                for m, nt in xm:
                    out["xgb"][a:a + chunk] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE * KEEP_XGB) / len(xm)
            for m in cm:
                out["cat"][a:a + chunk] += MF.calibrate(m.predict(X, prediction_type="Probability", thread_count=12)[:, 1],
                                                        MF.NEG_RATE * KEEP_CAT) / len(cm)
            if mm:
                Xt = prep.transform(X)
                for m in mm:
                    out["mlp"][a:a + chunk] += MF.calibrate(NN.predict([m], Xt), MF.NEG_RATE * KEEP_MLP) / len(mm)
        return pd.DataFrame({k + "F": v.astype(np.float32) for k, v in out.items()}, index=R._key(F))

    # Q: test (+ 분위 매핑, 기준 분포 = fold 42 B 유저 후보, V9과 같은 방식에 FREEDOM 열 추가)
    qpath = OUTPUT_DIR / "kwonyeonghun_V10_Q_raw.pkl"
    if not qpath.exists():
        t = time.time()
        hb42 = R.halves(42, None, A)[1]
        ref = attach(pd.read_pickle(hb42), DF / "o42_B.npy").sample(1_500_000, random_state=0)
        cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for h in "AB":
            half = fold_path(None).with_name(fold_path(None).stem + f"_{h}.pkl")
            F = attach(R.load(half), DF / f"test_{h}.npy")
            R.qmap(F, ref, cols)
            parts.append(predict(F))
            del F
        pd.concat(parts).to_pickle(qpath)
        del ref
        log(f"Q 예측 ({time.time() - t:.0f}s)")
    Q10 = pd.read_pickle(qpath)
    Ps10 = []
    for s in P_SUBS:
        ppath = OUTPUT_DIR / f"kwonyeonghun_V10_P{s}_raw.pkl"
        if not ppath.exists():
            t = time.time()
            parts = []
            for h in "AB":
                half = fold_path(s).with_name(fold_path(s).stem + f"_{h}.pkl")
                F = attach(R.load(half), DF / f"o{s}_{h}.npy")
                F = F[F["y"] == 0]  # 그 분할에서 뺀 10%는 전체 train에서는 이미 본 상품
                parts.append(predict(F))
                del F
            pd.concat(parts).to_pickle(ppath)
            log(f"P_{s} 예측 ({time.time() - t:.0f}s)")
        Ps10.append(pd.read_pickle(ppath))

    log(f"Q·P 예측 캐시 완료 ({time.time() - t0:.0f}s), RAM 여유 {free_ram():.1f}GB. 혼합·제출 파일은 mix10.py (새 프로세스)")


if __name__ == "__main__":
    main()
