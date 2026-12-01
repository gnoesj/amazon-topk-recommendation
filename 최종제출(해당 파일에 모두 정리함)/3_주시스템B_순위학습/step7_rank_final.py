"""[주 시스템 B 7단계] 순위 학습 XGBoost(rank:ndcg) 최종 학습과 Q·P 점수 — 4단계(step4_train_final.py)와 같은 파일·처리 — 담당: kwonyeonghun (권영훈)

  학습: 4단계와 같은 64개 파일(학습 fold 32개 x A·B), 오답 표본 KEEP 0.3(RAM 32GB 기준; 4단계와 같은 난수 규칙), 정답 있는 사용자만.
        시드 42·43·44, 트리 수 = 6단계 평균 x 1.2 (4단계와 같은 규칙).
  보정: 순위 점수는 확률이 아니므로, 학습에 쓰지 않은 분할 o16(P 첫 분할)의 전체 후보(정답 포함)로 Platt σ(a·점수 + b)를 맞춤
        → outputs/V14/rank_calib.json. (Q·P 평균은 후보가 아니면 0점이라 확률 척도가 필요)
  Q·P: 4단계와 같은 파일·처리 → 순위 점수 저장 (확률 변환은 4_15core보정과결합에서).
결과: outputs/V14/pred_Q_rank.pkl, pred_P{s}_rank.pkl (열 "margin", 행 = pred_Q.pkl / pred_P{s}.pkl과 같은 키)
다음: 4_15core보정과결합/rescore_and_combine.py --third rank (주 시스템 B 점수 = (1 − w)·σ(a·점수 + b) + w·MLP)

    python "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습/step7_rank_final.py"
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_config as C  # noqa: E402
import ranker as R  # noqa: E402
from step4_train_final import load_half  # noqa: E402
from base_features import log  # noqa: E402
from step6_rank_local import RANK_PARAMS, platt, predict_margin, rank_stream  # noqa: E402

SEEDS = (42, 43, 44)
KEEP = 0.3  # RAM 32GB 기준: 4단계(이진, 오답 0.4, 2,750만 행) 대신 0.3 → 약 2,080만 행


def main():
    import xgboost as xgb

    t0 = time.time()
    dec = json.loads((C.OUT / "rank_decision.json").read_text())
    log(f"[rank] 6단계 결과: {dec}")  # 최종 제출 실행은 6단계 판정(−0.60%, 기준 −0.5%)과 관계없이 진행했다
    MD = C.OUT / "models_rank"
    MD.mkdir(parents=True, exist_ok=True)
    paths = [C.sub_path(o, h, "v13") for o in C.TRAIN_FOLDS for h in "AB"]
    assert all(q.exists() for q in paths), [q.name for q in paths if not q.exists()]
    feats = C.feats_for(R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw"), "v13")
    xr = round(np.mean(dec["trees"]) * 1.2)
    log(f"[rank] 학습 파일 {len(paths)}개, 특징 {len(feats)}개, 트리 {xr}, 시드 {SEEDS}")

    todo = [s for s in SEEDS if not (MD / f"xgb_s{s}.json").exists()]
    if todo:
        t = time.time()
        dtr = rank_stream(paths, feats, keep=KEEP)
        log(f"[rank] 학습 행렬 {dtr.num_row():,}행 ({time.time() - t:.0f}s)")
        for s in todo:
            t = time.time()
            m = xgb.train({**RANK_PARAMS, "seed": s}, dtr, xr)
            m.save_model(MD / f"xgb_s{s}.json")
            (MD / f"xgb_s{s}.trees").write_text(str(xr))
            log(f"[rank] seed {s}: 트리 {xr}개 ({time.time() - t:.0f}s)")
        del dtr
    log(f"[rank] 학습 완료 ({(time.time() - t0) / 60:.0f}분)")
    models = []
    for s in SEEDS:
        m = xgb.Booster()
        m.load_model(MD / f"xgb_s{s}.json")
        models.append((m, int((MD / f"xgb_s{s}.trees").read_text())))

    def frame(F):
        return pd.DataFrame({"margin": predict_margin(models, F, feats).astype(np.float32)}, index=R._key(F))

    def check(D, ref_path):
        ref = pd.read_pickle(ref_path)
        assert len(ref) == len(D) and np.array_equal(ref.index.to_numpy(), D.index.to_numpy()), f"행이 다름: {ref_path.name}"

    # P (o16 먼저: 전체 후보로 Platt 보정)
    cal = C.OUT / "rank_calib.json"
    for s in C.P_SUBS:
        ppath = C.OUT / f"pred_P{s}_rank.pkl"
        if ppath.exists() and (s != C.P_SUBS[0] or cal.exists()):
            continue
        t = time.time()
        parts, ms, ys = [], [], []
        for h in "AB":
            F = load_half(C.half_path(f"o{s}", h))
            D = frame(F)
            if s == C.P_SUBS[0]:
                ms.append(D["margin"].to_numpy(np.float64))
                ys.append(F["y"].to_numpy(np.float64))
            parts.append(D[F["y"].to_numpy() == 0])  # 4단계와 같음: 그 분할에서 뺀 10%는 전체 train에서는 이미 본 상품
            del F, D
        if s == C.P_SUBS[0]:
            m_, y_ = np.concatenate(ms), np.concatenate(ys)
            a, b = platt(m_, y_)
            p_ = 1 / (1 + np.exp(-(a * m_ + b)))
            cal.write_text(json.dumps({"a": a, "b": b, "fit_on": f"o{s}", "rows": int(len(m_)),
                                       "mean_p": float(p_.mean()), "pos_rate": float(y_.mean())}, indent=1))
            log(f"[rank] Platt 보정 (o{s} 전체 {len(m_):,}행): a={a:.4f}, b={b:.4f}, 평균 확률 {p_.mean():.5f} vs 정답률 {y_.mean():.5f}")
            del ms, ys, m_, y_, p_
        D = pd.concat(parts)
        check(D, C.OUT / f"pred_P{s}.pkl")
        D.to_pickle(ppath)
        log(f"[rank] P_{s} 점수 ({time.time() - t:.0f}s)")

    # Q = test 후보 (4단계와 같은 기준 표본으로 분위 매핑)
    qpath = C.OUT / "pred_Q_rank.pkl"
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
            parts.append(frame(F))
            del F
        del ref
        D = pd.concat(parts)
        check(D, C.OUT / "pred_Q.pkl")
        D.to_pickle(qpath)
        log(f"[rank] Q 점수 {len(D):,}행 ({time.time() - t:.0f}s)")
    log(f"[rank] Q·P 점수 캐시 완료 ({(time.time() - t0) / 60:.0f}분). 다음은 4_15core보정과결합/rescore_and_combine.py --third rank")


if __name__ == "__main__":
    main()
