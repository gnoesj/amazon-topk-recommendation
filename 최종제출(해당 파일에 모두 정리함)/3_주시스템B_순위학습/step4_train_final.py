"""[주 시스템 B = A(V13) 코드 + [V14] 변경, 4단계] 최종 학습과 Q·P 예측 캐시 — V12 제출 방식 그대로 — 담당: kwonyeonghun (권영훈)

decision.json의 go가 True일 때만 실행 (아니면 멈춤; 강제로 하려면 환경 변수 V13_FORCE=1).
  학습: v13 갈래, 학습 fold 32개 x A·B 유저 표본 64개 파일. XGBoost 시드 3개(트리 = 로컬 평균 x 1.2), 신경망 시드 5개(에폭 = 로컬 중앙값).
        추가 오답 표본 0.4 (RAM 32GB 기준, V12와 같음; 확률 보정에 반영)
  Q = test 후보(전체 train) → 분위 매핑(기준 = fold 42 B 유저 후보 150만 행) → 예측
  P = 분할 시드 16~23의 후보 중 y==0 행 → 예측 (fold마다 약 30분)
캐시: outputs/V14/pred_Q.pkl, pred_P{s}.pkl. 혼합·제출 파일은 step5_blend_predict.py (새 프로세스).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as C  # noqa: E402
import features as FT  # noqa: E402
import multifold_training as MF  # noqa: E402
import mlp_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402
import candidate_sources as V  # noqa: E402
from base_features import log  # noqa: E402

XGB_SEEDS = (42, 43, 44)
MD = C.OUT / "models"


def xgb_stream(paths, feats, keep):
    """표본 파일을 하나씩 읽어 오답을 keep 비율만 남기고 넘기는 학습 행렬 (V10 final10.py와 같음)."""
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


def load_half(path, arm="v13"):
    F = pd.read_pickle(path)
    F = F[V.arm_mask(F["src"].to_numpy(), arm)].reset_index(drop=True)
    return FT.add_rank_features(F, R.RANKED)


def main():
    import xgboost as xgb

    t0 = time.time()
    dec = json.loads((C.OUT / "decision.json").read_text())
    log(f"V13 로컬 결정: {dec}")
    if not dec["go"] and os.environ.get("V13_FORCE") != "1":
        log("로컬 교차 평가에서 v13이 v12보다 높지 않아 멈춤 (미리 정한 규칙). 강제로 하려면 V13_FORCE=1")
        return
    MD.mkdir(parents=True, exist_ok=True)
    paths = [C.sub_path(o, h, "v13") for o in C.TRAIN_FOLDS for h in "AB"]
    assert all(q.exists() for q in paths), [q.name for q in paths if not q.exists()]
    feats = C.feats_for(R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw"), "v13")
    xr = round(np.mean(dec["xgb_trees"]) * 1.2)
    me = int(np.median(dec["mlp_epochs"]))
    log(f"학습 파일 {len(paths)}개, 특징 {len(feats)}개. 반복 수: XGBoost {xr}, 신경망 에폭 {me}")
    todo = [s for s in XGB_SEEDS if not (MD / f"xgb_s{s}.json").exists()]
    if todo:
        t = time.time()
        R.KIND = "xgb"
        dtr = xgb_stream(paths, feats, C.KEEP_FINAL)
        log(f"[xgb] 학습 행렬 {dtr.num_row():,}행 ({time.time() - t:.0f}s)")
        for s in todo:
            t = time.time()
            m, nt = R.fit(dtr, s, rounds=xr)
            m.save_model(MD / f"xgb_s{s}.json")
            (MD / f"xgb_s{s}.trees").write_text(str(int(nt)))
            log(f"[xgb] seed {s}: 트리 {nt}개 ({time.time() - t:.0f}s)")
        del dtr
    MF.train_mlp(MD, paths, feats, C.MLP_SEEDS, epochs=me, keep_neg=C.KEEP_FINAL)
    log(f"학습 완료 ({(time.time() - t0) / 60:.0f}분)")

    xm = []
    for s in XGB_SEEDS:
        m = xgb.Booster()
        m.load_model(MD / f"xgb_s{s}.json")
        xm.append((m, int((MD / f"xgb_s{s}.trees").read_text())))
    prep = pd.read_pickle(MD / "mlp_prep.pkl")
    mm = [NN.load(MD / f"mlp_s{s}.pt", prep.dim) for s in C.MLP_SEEDS]
    rate = MF.NEG_RATE * C.KEEP_FINAL

    def predict(F, chunk=2_000_000):
        out = {"xgb": np.zeros(len(F)), "mlp": np.zeros(len(F))}
        for a in range(0, len(F), chunk):
            X = F.iloc[a:a + chunk][feats].to_numpy(np.float32)
            d = xgb.DMatrix(X, feature_names=list(feats))
            for m, nt in xm:
                out["xgb"][a:a + chunk] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), rate) / len(xm)
            Xt = prep.transform(X)
            for m in mm:
                out["mlp"][a:a + chunk] += MF.calibrate(NN.predict([m], Xt), rate) / len(mm)
            del X, d, Xt
        return pd.DataFrame({"xgb": out["xgb"].astype(np.float32), "cat": np.zeros(len(F), np.float32),
                             "mlp": out["mlp"].astype(np.float32),
                             "old": ((F["src"].to_numpy() & V.OLD_BIT) != 0).astype(np.int8)}, index=R._key(F))

    qpath = C.OUT / "pred_Q.pkl"
    if not qpath.exists():
        t = time.time()
        ref = pd.read_pickle(C.eval_path("v13"))
        ref = ref.sample(min(1_500_000, len(ref)), random_state=0)
        cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for h in "AB":
            F = load_half(C.half_path("test", h))
            R.qmap(F, ref, cols)
            parts.append(predict(F))
            del F
        pd.concat(parts).to_pickle(qpath)
        del ref
        log(f"Q 예측 ({time.time() - t:.0f}s)")
    for s in C.P_SUBS:
        ppath = C.OUT / f"pred_P{s}.pkl"
        if ppath.exists():
            continue
        t = time.time()
        parts = []
        for h in "AB":
            F = load_half(C.half_path(f"o{s}", h))
            F = F[F["y"] == 0]  # 그 분할에서 뺀 10%는 전체 train에서는 이미 본 상품
            parts.append(predict(F))
            del F
        pd.concat(parts).to_pickle(ppath)
        log(f"P_{s} 예측 ({time.time() - t:.0f}s)")
    log(f"Q·P 예측 캐시 완료 ({(time.time() - t0) / 60:.0f}분). 혼합·제출 파일은 step5_blend_predict.py")


if __name__ == "__main__":
    main()
