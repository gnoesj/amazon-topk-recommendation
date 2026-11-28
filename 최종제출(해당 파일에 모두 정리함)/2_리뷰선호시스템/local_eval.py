"""V6 로컬 실험 (최상윤) — V4와 같은 fold·feature로 랭커 쪽 개선 여지를 B 유저에서 측정합니다.

평가: fold 42의 B 유저 18,022명 (랭커 학습에는 A 유저만 사용, B는 전혀 보지 않음).
비교: 같은 B 유저끼리 paired bootstrap (2,000회), 시드 3개 평균 예측끼리.

    python .../local_eval.py curve      # 학습 데이터 양 효과: A 유저 50% vs 100%로 학습
    python .../local_eval.py diverse    # 성격이 다른 랭커 앙상블 효과

[curve]   제출용 랭커는 A 유저(전체의 절반)로만 학습돼 있다. 학습 데이터를 늘렸을 때의 이득을
          'A의 절반 → A 전체'로 재서, 제출 때 'A 전체 → 전체 유저'로 늘리는 것이 가치 있는지 가늠한다.
[diverse] V4 랭커(XGBoost binary, feature 전부)와 성격이 다른 랭커를 유저 안 순위 평균으로 섞는다.
          최재성 14단계: 같은 feature에서 목적함수만 바꾼 LightGBM끼리는 이득 없음 → 라이브러리·feature 구성을 바꾼다.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "공통모듈"))  # 두 시스템 공통 모듈
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_ops as gpu  # noqa: E402
import lightgbm as lgb  # noqa: E402
import ranker as R  # noqa: E402
import xgboost as xgb  # noqa: E402
from base_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (42, 1, 2)
SEEDS = (42, 43, 44)
ROUNDS = 1800
ORDER_FEATS = ("ord_",)  # 파일 순서(Dataset Ordering Artifact) 계열 feature 접두사


def setup():
    """A/B 유저, B 유저 정답, 학습 파일 경로, B 평가 프레임 경로."""
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    usB = np.array(sorted(set(gt) - set(A.tolist())))
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)
    train_parts = []
    for o in FOLDS:
        half = R.halves(o, None, A)[0]
        R.load_train_part(half)
        train_parts.append(half.with_name(half.stem + "pos.pkl"))
    evalB = R.halves(FOLDS[0], None, A)[1]
    return A, gt, usB, den, train_parts, evalB


def split_b(usB):
    """B 유저를 B1(개발용: 분석·실험 선택)과 B2(최종 확인용: 모든 결정이 끝난 뒤 한 번만)로 나눈다."""
    b1 = np.sort(np.random.default_rng(2026).choice(usB, len(usB) // 2, replace=False))
    return b1, np.setdiff1d(usB, b1)


def hits(u, i, pred, gt, usB):
    rec = R.top_k(u, i, pred)
    return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)


def user_rank(u, pred):
    """유저 안 순위 점수 (1 = 최고, 클수록 나쁨). 서로 다른 랭커의 확률 스케일 차이를 없애고 섞기 위함."""
    o = np.lexsort((-pred, u))
    r = np.empty(len(pred), np.float32)
    uo = u[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
    r[o] = np.arange(len(uo)) - start + 1
    return r


def train_parts_frame(parts, keep_users=None, eval_users=None):
    """랭커 학습 프레임. eval_users를 주면 학습 유저와 겹치지 않는지 검사 (누수 방지)."""
    F = pd.concat([pd.read_pickle(q) for q in parts], ignore_index=True)
    if keep_users is not None:
        F = F[np.isin(F["user_id"].to_numpy(), keep_users)].reset_index(drop=True)
    if eval_users is not None:
        overlap = np.intersect1d(F["user_id"].unique(), eval_users)
        assert len(overlap) == 0, f"평가 유저 {len(overlap)}명이 랭커 학습 데이터에 포함됨 — 누수"
    return F


def xgb_models(F, feats, tag, seeds=SEEDS, params=None):
    """XGBoost binary 랭커를 시드별로 학습 (저장된 모델이 있으면 불러옴)."""
    mdir = OUTPUT_DIR / f"sean237333_V6_{tag}"
    mdir.mkdir(exist_ok=True)
    out = []
    dtr = None
    for sd in seeds:
        q = mdir / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            if dtr is None:
                dtr = xgb.QuantileDMatrix(F[feats], F["y"], max_bin=R.XGB_PARAMS["max_bin"])
            m = xgb.train({**R.XGB_PARAMS, **(params or {}), "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
        out.append(m)
    log(f"  모델 준비: {tag} ({len(out)}개)")
    return out


def lgb_models(F, feats, tag, seeds=SEEDS):
    """LightGBM binary 랭커 (CPU). 한글 경로 문제로 모델은 문자열로 저장."""
    mdir = OUTPUT_DIR / f"sean237333_V6_{tag}"
    mdir.mkdir(exist_ok=True)
    out = []
    ds = None
    for sd in seeds:
        q = mdir / f"seed{sd}.txt"
        if q.exists():
            out.append(lgb.Booster(model_str=q.read_text(encoding="utf-8")))
            continue
        if ds is None:
            ds = lgb.Dataset(F[feats], F["y"], free_raw_data=False)
        t = time.time()
        m = lgb.train({**R.LGB_PARAMS, "seed": sd}, ds, num_boost_round=ROUNDS)
        q.write_text(m.model_to_string(), encoding="utf-8")
        log(f"    lgb seed {sd} 학습 {time.time() - t:.0f}s")
        out.append(m)
    log(f"  모델 준비: {tag} ({len(out)}개)")
    return out


def predict_mean(models, FB, feats):
    return np.mean([R.predict(m, FB, feats, ROUNDS) for m in models], axis=0)


def curve(args):
    A, gt, usB, den, parts, evalB = setup()
    FB = R.load(evalB)
    uB, iB = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
    F = train_parts_frame(parts, eval_users=usB)
    feats = R.feats_of(F.iloc[:5], "raw")
    log(f"학습 {len(F):,}행 (A 유저 {len(A):,}명) | 평가 B 유저 {len(usB):,}명, feature {len(feats)}개")
    res = {}
    half_users = np.random.default_rng(7).choice(np.sort(A), len(A) // 2, replace=False)
    for name, keep in (("A50", half_users), ("A100", None)):
        Fk = F if keep is None else F[np.isin(F["user_id"].to_numpy(), keep)].reset_index(drop=True)
        tag = "xgb_raw_A" if keep is None else "xgb_raw_A50"
        ms = xgb_models(Fk, feats, tag)
        hs = [hits(uB, iB, R.predict(m, FB, feats, ROUNDS), gt, usB) for m in ms]
        for sd, h in zip(SEEDS, hs):
            log(f"  [{name}] seed {sd}: {h.sum() / den.sum():.5f}")
        res[name] = np.mean(hs, axis=0)
        log(f"  [{name}] 학습 {len(Fk):,}행 → Recall@20 {res[name].sum() / den.sum():.5f}")
        del Fk
    R.paired("A100 − A50 (학습 유저 2배)", res["A100"], res["A50"], den)
    np.savez(OUTPUT_DIR / "sean237333_V6_curve.npz", usB=usB, den=den, **res)


def paired(name, h, h0, den):
    """같은 유저끼리 bootstrap (유저 단위 재표집 후 전체 hit 합 / 전체 정답 합)."""
    d = h - h0
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    boots = d[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    log(f"  >> {name}: {d.sum() / den.sum():+.5f} ({d.sum() / h0.sum() * 100:+.2f}%)  95% CI [{lo:+.5f}, {hi:+.5f}]  "
        f"P(차이≤0)={(boots <= 0).mean():.3f}")


def diverse(args):
    A, gt, usB_all, _, parts, evalB = setup()
    usB, _ = split_b(usB_all)  # 평가는 B1(개발용)만. B2는 최종 확인 때 한 번만 쓴다
    gt = {u: gt[u] for u in usB}
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)
    FB = R.load(evalB)
    FB = FB[np.isin(FB["user_id"].to_numpy(), usB)].reset_index(drop=True)
    uB, iB = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
    F = train_parts_frame(parts, eval_users=usB_all)
    feats = R.feats_of(F.iloc[:5], "raw")
    feats_noord = [c for c in feats if not c.startswith(ORDER_FEATS) and "ord_" not in c]
    log(f"학습 {len(F):,}행 | feature 전부 {len(feats)}개, 순서 feature 제외 {len(feats_noord)}개")

    preds = {}
    t = time.time()
    preds["xgb"] = predict_mean(xgb_models(F, feats, "xgb_raw_A"), FB, feats)
    log(f"  xgb (V4 랭커) 예측 {time.time() - t:.0f}s")
    t = time.time()
    preds["xgb_noord"] = predict_mean(xgb_models(F, feats_noord, "xgb_noord"), FB, feats_noord)
    log(f"  xgb 순서 feature 제외 예측 {time.time() - t:.0f}s")
    t = time.time()
    preds["lgb"] = predict_mean(lgb_models(F, feats, "lgb_raw"), FB, feats)
    log(f"  lgb 예측 {time.time() - t:.0f}s")
    del F

    res = {k: hits(uB, iB, p, gt, usB) for k, p in preds.items()}
    ranks = {k: user_rank(uB, p) for k, p in preds.items()}
    combos = {
        "xgb+lgb": ("xgb", "lgb"),
        "xgb+xgb_noord": ("xgb", "xgb_noord"),
        "xgb+lgb+xgb_noord": ("xgb", "lgb", "xgb_noord"),
    }
    for name, keys in combos.items():
        res[name] = hits(uB, iB, -np.mean([ranks[k] for k in keys], axis=0), gt, usB)
    # 확률 평균 (같은 binary 목적이라 스케일이 비슷한 경우)
    res["xgb+lgb (확률 평균)"] = hits(uB, iB, (preds["xgb"] + preds["lgb"]) / 2, gt, usB)

    log("== 결과 (B1 유저, 각 랭커 시드 3개 평균)")
    for k, h in res.items():
        log(f"  {k:24s} Recall@20 = {h.sum() / den.sum():.5f}")
    for k, h in res.items():
        if k != "xgb":
            paired(f"{k} − xgb", h, res["xgb"], den)
    np.savez(OUTPUT_DIR / "sean237333_V6_diverse_B1.npz", usB=usB, den=den,
             **{k.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", ""): v for k, v in res.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["curve", "diverse"])
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    (curve if args.mode == "curve" else diverse)(args)


if __name__ == "__main__":
    main()
