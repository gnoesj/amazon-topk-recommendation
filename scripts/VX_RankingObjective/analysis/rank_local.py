"""[V11 순위 목적 2단계] 순위 목적 XGBoost를 V10 로컬 3종 혼합에 더하면 오르는가 — fold 32개 — 담당: kwonyeonghun (권영훈)

1단계(rank_gate.py, fold 3개) 결과: ndcg_t20만 쓸 만함 (단일 −0.9%, binary와 섞기 시드 쌍별 +1.08% / −0.47%로 판정 불가).
  진단(rank_curve.py): 트리 750개 이후 Recall@20 평평, 끝까지 학습해도 binary 단일보다 약 1% 낮음 → 단독 대체는 아님, 섞기 가치만 확인.
V10 로컬과 같은 조건으로 학습:
  학습 = fold 32개의 A 유저 표본(FREEDOM 특징 사본 …sub20f.pkl), 조기 종료 = fold 42 B 표본(ndcg@5, 인내 300), 시드 42·43.
평가 = fold 42 B 유저 전체 후보 (18,022명). 기준 = V10 로컬 혼합 (V10_local/decision.json: xgb F, cat V9, mlp F, w_cat 0.4, w_mlp 0.5).
섞기 공간: 유저 안 표준화 z. 기준 z(logit(V10 혼합)), 더하는 것 z(순위 모델 2시드 margin 평균).
  점수 = (1 − w)·z(V10) + w·z(순위), w ∈ {0, 0.1, …, 0.5}. w = 0이면 V10 로컬과 순위가 똑같음.
대조군 (미리 정함): 같은 방식으로 binary XGBoost(V10 로컬 xgb F)를 한 번 더 더함 — 단순히 XGBoost 비중을 키운 효과와 구분.
판정: w를 B 유저 반쪽에서 고르고 다른 반쪽에서 평가(교차, v10_local.py와 같은 나눔) → 순위 모델 교차 > V10 교차 이고 > 대조군 교차.

    python scripts/VX_RankingObjective/analysis/rank_local.py <변형 이름: ndcg_t5 | ndcg_t20 | pairwise>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from rank_gate import VARIANTS, train_rank  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

SEEDS = (42, 43)
WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
D10 = OUTPUT_DIR / "V10_local"


def f_path(p):
    return p.with_name(p.stem + "f.pkl")


def main():
    import xgboost as xgb

    name = sys.argv[1]
    D = OUTPUT_DIR / "V11_rank_local" / name
    D.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)

    paths = [f_path(MF.subs_of(o, A)[0]) for o in MF.TRAIN_FOLDS]
    hb = R.halves(SEED, None, A)[1]
    dva = f_path(MF.sub_file(hb))
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    assert "fr_s" in feats and "fr_rank" in feats and len(feats) == 100, len(feats)
    log(f"{name}: 학습 fold {len(paths)}개, 특징 {len(feats)}개, 설정 {VARIANTS[name]}")
    # 조기 종료: rank_curve.py에서 pre@4는 잡음이 커서 일찍 멈춤 → 검증 표본 곡선이 매끄러운 ndcg@5, 인내 300
    train_rank(D, paths, feats, SEEDS, dva, VARIANTS[name], evals=["pre@4", "ndcg@5"], early=300)

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    if not (D / "margin.npy").exists():
        t = time.time()
        OB = R.load(hb)
        assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
        OB["fr_s"], OB["fr_rank"] = np.load(OUTPUT_DIR / "V10_freedom" / "o42_B.npy")
        X = OB[feats].to_numpy(np.float32)
        del OB
        mg = np.zeros(len(u), np.float64)
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(D / f"xgb_s{s}.json")
            nt = int((D / f"xgb_s{s}.trees").read_text())
            for a in range(0, len(u), 2_000_000):
                mg[a:a + 2_000_000] += m.predict(xgb.DMatrix(X[a:a + 2_000_000], feature_names=list(feats)),
                                                 iteration_range=(0, nt), output_margin=True)
        np.save(D / "margin.npy", (mg / len(SEEDS)).astype(np.float32))
        del X
        log(f"B 유저 {len(u):,}행 예측 ({time.time() - t:.0f}s)")
    mr = np.load(D / "margin.npy").astype(np.float64)

    dec = json.loads((D10 / "decision.json").read_text())
    p10, p9 = dict(np.load(D10 / "pred10.npz")), dict(np.load(OUTPUT_DIR / "V9_local" / "pred9.npz"))
    src = {"": p9, "F": p10}
    P = {k: src[dec[k]][k] for k in ("xgb", "cat", "mlp")}
    base = MF.blend(P, dec["w_cat"], dec["w_mlp"]).astype(np.float64)

    y = np.isin(u.astype(np.int64) * 100000 + i, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    pos = np.searchsorted(usB, u)
    assert np.array_equal(usB[pos], u)
    nU = len(usB)
    cnt = np.bincount(pos, minlength=nU).astype(float)

    def hits(score):
        o = np.lexsort((-score, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
        top = top[y[top]]
        return np.bincount(pos[top], minlength=nU).astype(float)

    def uz(s):
        mu = np.bincount(pos, s, nU) / cnt
        sd = np.sqrt(np.maximum(np.bincount(pos, s * s, nU) / cnt - mu ** 2, 1e-12))
        return (s - mu[pos]) / sd[pos]

    def logit(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    rate = lambda h: h.sum() / den.sum()  # noqa: E731
    h_v10 = hits(base)
    ref = np.load(OUTPUT_DIR / "kwonyeonghun_hitsB_V10_blend.npy")
    log(f"V10 로컬 혼합 {rate(h_v10):.5f} (저장값 {ref[1].sum() / ref[2].sum():.5f}), 순위 모델 단독 {rate(hits(mr)):.5f}, "
        f"binary XGBoost 단독 {rate(hits(P['xgb'])):.5f}")
    zb = uz(logit(base))
    adds = {name: uz(mr), "대조군 binary XGB": uz(logit(P["xgb"].astype(np.float64)))}
    half = np.random.default_rng(7).random(nU) < 0.5  # v10_local.py와 같은 나눔
    res = {}
    for k, z in adds.items():
        H = {w: hits((1 - w) * zb + w * z) for w in WS}
        log(f"== + {k}: " + ", ".join(f"w{w}: {rate(H[w]):.5f}" for w in WS))
        cvh, ch = np.zeros(nU), []
        for h in (half, ~half):
            w = max(WS, key=lambda w: H[w][h].sum())
            ch.append(w)
            cvh[~h] = H[w][~h]
        res[k] = cvh
        log(f"   교차 선택 {rate(cvh):.5f} (고른 w {ch})")
        R.paired(f"+ {k} 교차 − V10 로컬", cvh, h_v10, den)
    R.paired(f"+ {name} 교차 − 대조군 교차", res[name], res["대조군 binary XGB"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
