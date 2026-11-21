"""[V12 3단계] 최종 학습과 Q·P 예측 캐시 — V10 제출 방식 그대로, 후보·특징만 V12 — 담당: kwonyeonghun (권영훈)

V12_local/decision.json을 따른다 (go=False면 실행하지 않음 — 미리 정한 규칙):
  랭커 3종을 학습 fold 32개 x A·B 유저 표본 64개 파일(outputs/V12/o*_{A,B}sub.pkl)로 학습.
    반복 수 = V12 로컬 결과에서 V9·V10과 같은 규칙 (XGBoost·CatBoost: 로컬 트리 수 평균 x 1.2, 신경망: 로컬 에폭 중앙값)
    메모리 설정: XGBoost 오답 40%, CatBoost 25%, 신경망 40% 추가 표본 (확률 보정에 반영; V10은 50·25·50, 아래 KEEP 주석 참고)
    CatBoost 특징 = 로컬에서 고른 종류 (full 102개 / base 98개)
  Q = test 후보(전체 train) → 분위 매핑(기준 = V12 fold 42 B 유저 후보 150만 행) → 예측
  P = 분할 시드 16~23의 후보 중 y==0 행 → 예측
혼합과 제출 파일은 mix12.py가 새 프로세스에서 한다 (V10과 같은 이유: 메모리).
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
import nn_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402
from final10 import xgb_stream  # noqa: E402
from freedom_feats import free_ram_gb as free_ram  # noqa: E402
from gnoesj_features import log  # noqa: E402
from l3cand import OLD_BIT  # noqa: E402
from v12_local import NEW  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402

DL, D12, MD = OUTPUT_DIR / "V12_local", OUTPUT_DIR / "V12", OUTPUT_DIR / "V12_models"
XGB_SEEDS, CAT_SEEDS, MLP_SEEDS = (42, 43, 44), (42, 43), (42, 43, 44, 45, 46)
KEEP_XGB, KEEP_CAT, KEEP_MLP = 0.4, 0.25, 0.4
# [V12] V10은 XGBoost·신경망 0.5. V12 학습 파일은 행 +7%·열 +2라서 0.5로는 XGBoost 학습 행렬을 만들 때 RAM 97%에 닿음
#  (11/21 06:29, 감시 스크립트가 95% 한도로 종료). 0.4로 학습 행 약 19% 감소. 확률 보정은 NEG_RATE·KEEP으로 자동 반영.
P_SUBS = list(range(16, 24))


def counts(d, name, seeds, ext):
    return [int((d / f"{name}_s{s}.{ext}").read_text()) for s in seeds]


def main():
    t0 = time.time()
    dec = json.loads((DL / "decision.json").read_text())
    log(f"V12 로컬 결정: {dec}")
    if not dec["go"]:
        log("로컬 교차 평가가 V10보다 높지 않아 제출 파일을 만들지 않음 (미리 정한 규칙)")
        return
    MD.mkdir(exist_ok=True)
    paths = [D12 / f"o{o}_{h}sub.pkl" for o in MF.TRAIN_FOLDS for h in "AB"]
    assert all(q.exists() for q in paths)
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    cat_feats = feats if dec["cat"] == "cat_full" else [c for c in feats if c not in NEW]
    xr = round(np.mean(counts(DL, "xgb", (42, 43), "trees")) * 1.2)
    cr = round(np.mean(counts(DL / dec["cat"], "cat", (42, 43), "trees")) * 1.2)
    me = int(np.median(counts(DL, "mlp", MLP_SEEDS, "epochs")))
    log(f"학습 파일 {len(paths)}개, 특징 {len(feats)}개 (CatBoost {dec['cat']} {len(cat_feats)}개). "
        f"반복 수: XGBoost {xr}, CatBoost {cr}, 신경망 에폭 {me}")
    todo = [s for s in XGB_SEEDS if not (MD / f"xgb_s{s}.json").exists()]
    if todo:
        t = time.time()
        R.KIND = "xgb"
        dtr = xgb_stream(paths, feats, KEEP_XGB)
        log(f"[xgb] 학습 행렬 {dtr.num_row():,}행 ({time.time() - t:.0f}s), RAM 여유 {free_ram():.1f}GB")
        for s in todo:
            t = time.time()
            m, nt = R.fit(dtr, s, rounds=xr)
            m.save_model(MD / f"xgb_s{s}.json")
            (MD / f"xgb_s{s}.trees").write_text(str(int(nt)))
            log(f"[xgb] seed {s}: 트리 {nt}개 ({time.time() - t:.0f}s)")
        del dtr
    use_cat = dec["w_cat"] > 0  # 비중 0이면 학습·예측하지 않음 (V10 final10.py와 같은 규칙; 시간·메모리 절약)
    if use_cat:
        MF.train_cat(MD, paths, cat_feats, CAT_SEEDS, keep_neg=KEEP_CAT, iters=cr)
    else:
        log("CatBoost 비중 0 → 학습·예측 생략 (혼합에서 0점)")
    MF.train_mlp(MD, paths, feats, MLP_SEEDS, epochs=me, keep_neg=KEEP_MLP)
    log(f"학습 완료 ({time.time() - t0:.0f}s), 여유 디스크 {shutil.disk_usage(MD).free / 1e9:.0f}GB, RAM 여유 {free_ram():.1f}GB")

    import xgboost as xgb
    from catboost import CatBoostClassifier

    xm = []
    for s in XGB_SEEDS:
        m = xgb.Booster()
        m.load_model(MD / f"xgb_s{s}.json")
        xm.append((m, int((MD / f"xgb_s{s}.trees").read_text())))
    cm = []
    for s in (CAT_SEEDS if use_cat else ()):
        m = CatBoostClassifier()
        m.load_model(str(MD / f"cat_s{s}.cbm"))
        cm.append(m)
    prep = pd.read_pickle(MD / "mlp_prep.pkl")
    mm = [NN.load(MD / f"mlp_s{s}.pt", prep.dim) for s in MLP_SEEDS]

    def predict(F, chunk=2_000_000):
        out = {k: np.zeros(len(F)) for k in ("xgb", "cat", "mlp")}
        for a in range(0, len(F), chunk):
            X = F.iloc[a:a + chunk][feats].to_numpy(np.float32)
            Xc = F.iloc[a:a + chunk][cat_feats].to_numpy(np.float32) if cm else None
            d = xgb.DMatrix(X, feature_names=list(feats))
            for m, nt in xm:
                out["xgb"][a:a + chunk] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE * KEEP_XGB) / len(xm)
            for m in cm:
                out["cat"][a:a + chunk] += MF.calibrate(m.predict(Xc, prediction_type="Probability", thread_count=12)[:, 1],
                                                        MF.NEG_RATE * KEEP_CAT) / len(cm)
            Xt = prep.transform(X)
            for m in mm:
                out["mlp"][a:a + chunk] += MF.calibrate(NN.predict([m], Xt), MF.NEG_RATE * KEEP_MLP) / len(mm)
            del X, Xc, d, Xt
        return pd.DataFrame({**{k: v.astype(np.float32) for k, v in out.items()},
                             "old": ((F["src"].to_numpy() & OLD_BIT) != 0).astype(np.int8)}, index=R._key(F))

    qpath = OUTPUT_DIR / "kwonyeonghun_V12_Q.pkl"
    if not qpath.exists():
        t = time.time()
        ref = pd.read_pickle(D12 / "o42_Beval.pkl").sample(1_500_000, random_state=0)
        cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for h in "AB":
            F = R.load(D12 / f"test_{h}.pkl")
            R.qmap(F, ref, cols)
            parts.append(predict(F))
            del F
        pd.concat(parts).to_pickle(qpath)
        del ref
        log(f"Q 예측 ({time.time() - t:.0f}s), RAM 여유 {free_ram():.1f}GB")
    for s in P_SUBS:
        ppath = OUTPUT_DIR / f"kwonyeonghun_V12_P{s}.pkl"
        if ppath.exists():
            continue
        t = time.time()
        parts = []
        for h in "AB":
            F = R.load(D12 / f"o{s}_{h}.pkl")
            F = F[F["y"] == 0]  # 그 분할에서 뺀 10%는 전체 train에서는 이미 본 상품
            parts.append(predict(F))
            del F
        pd.concat(parts).to_pickle(ppath)
        log(f"P_{s} 예측 ({time.time() - t:.0f}s)")
    log(f"Q·P 예측 캐시 완료 ({(time.time() - t0) / 60:.0f}분). 혼합·제출 파일은 mix12.py (새 프로세스)")


if __name__ == "__main__":
    main()
