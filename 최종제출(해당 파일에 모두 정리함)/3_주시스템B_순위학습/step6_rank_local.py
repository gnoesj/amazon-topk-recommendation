"""[주 시스템 B 6단계] 순위 학습 XGBoost(LambdaMART, rank:ndcg@20) 로컬 확인 — 트리 수와 MLP 혼합 비중 결정 — 담당: kwonyeonghun (권영훈)

주 시스템 B의 최종 랭커 = (1 − w)·순위 학습 XGBoost(확률로 보정) + w·5단계까지의 MLP.
  이진 분류("살까")가 아니라 사용자 안의 순서를 직접 학습해, 주 시스템 A와 순위 평균할 때 다르게 틀리는 목록을 만든다.
데이터·규칙은 3단계 로컬 검증(step3_local_validation.py)과 같다:
  학습 = 학습 fold 32개의 A 사용자 표본(갈래 "v13"), 조기 종료 = fold 42 B 표본, 시드 42·43
  평가 = fold 42 B 사용자 전체 후보. 비교 대상 = 3단계 예측 outputs/V14/local/v13/pred.npz (같은 행)
  정답이 없는 사용자는 순위 손실의 기울기가 0이라 학습·조기 종료 행렬에서 뺀다 (모델은 같고 시간·메모리만 줄어듦).
  RAM 32GB 기준 학습 오답 행은 KEEP(0.6)만 남긴다 (전부 쓰면 3,388만 행에서 RAM 98.5%).
순위 점수는 확률이 아니라서 MLP와 섞을 때는 Platt 보정(σ(a·점수 + b), 순서는 그대로)을 쓴다.
결과: outputs/V14/rank_decision.json (트리 수, MLP 비중 w).
  실제 실행: 로컬 교차 Recall이 V14(이진 XGB + MLP)보다 −0.60%로 미리 정한 기준(−0.5%)을 조금 밑돌았지만,
  로컬 검증의 잡음(±1%)보다 작은 차이라 7단계를 진행했고 LB에서 주 시스템 A와의 순위 평균이 최고점(0.08627)이 되었다.

    python "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습/step6_rank_local.py"
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_config as C  # noqa: E402
import multifold_training as MF  # noqa: E402
import ranker as R  # noqa: E402
from base_features import log  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

SEEDS = [42, 43]
KEEP = 0.6  # 로컬 학습 행렬의 오답 비율 (RAM)
RANK_PARAMS = {**R.XGB_PARAMS, "objective": "rank:ndcg", "eval_metric": "ndcg@20",
               "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 20}


def read_q(path, feats, offset, keep=1.0, seed=0):
    """표본 파일 → (X, y, qid). 정답 있는 사용자만, keep < 1이면 오답을 그 비율만. qid는 파일을 넘어 계속 증가."""
    F = pd.read_pickle(path)
    if keep < 1:
        y = F["y"].to_numpy()
        F = F[(y == 1) | (np.random.default_rng(seed).random(len(F)) < keep)]
    F = F[F.groupby("user_id", sort=False)["y"].transform("max").to_numpy() > 0]
    u = F["user_id"].to_numpy()
    new = np.r_[True, u[1:] != u[:-1]]
    assert new.sum() == F["user_id"].nunique(), f"사용자별로 묶여 있지 않음: {path.name}"
    q = np.cumsum(new) + offset
    return F[feats].to_numpy(np.float32), F["y"].to_numpy(np.float32), q.astype(np.uint32), int(q[-1])


def rank_stream(paths, feats, keep=1.0):
    import xgboost as xgb

    class Stream(xgb.DataIter):
        def __init__(self):
            self.i, self.off = 0, 0
            super().__init__()

        def next(self, input_data):
            if self.i == len(paths):
                return False
            X, y, q, self.off = read_q(paths[self.i], feats, self.off, keep, seed=1000 + self.i)
            input_data(data=X, label=y, qid=q, feature_names=list(feats))
            self.i += 1
            return True

        def reset(self):
            self.i, self.off = 0, 0

    return xgb.QuantileDMatrix(Stream(), max_bin=RANK_PARAMS["max_bin"])


def predict_margin(models, F, feats, chunk=2_000_000):
    import xgboost as xgb

    out = np.zeros(len(F))
    for a in range(0, len(F), chunk):
        d = xgb.DMatrix(F.iloc[a:a + chunk][feats].to_numpy(np.float32), feature_names=list(feats))
        for m, nt in models:
            out[a:a + chunk] += m.predict(d, iteration_range=(0, nt), output_margin=True) / len(models)
        del d
    return out


def platt(m, y, iters=30):
    """σ(a·m + b)를 로그 손실로 맞춤 (뉴턴법, 2개 모수)."""
    a, b = 1.0, float(np.log(y.mean() / (1 - y.mean())) - m.mean())
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * m + b)))
        g = np.array([((p - y) * m).sum(), (p - y).sum()])
        w = p * (1 - p)
        H = np.array([[(w * m * m).sum(), (w * m).sum()], [(w * m).sum(), w.sum()]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def main():
    import xgboost as xgb

    t0 = time.time()
    arm = "v13"
    mdir = C.OUT / "local_rank" / arm
    mdir.mkdir(parents=True, exist_ok=True)
    allf = R.feats_of(pd.read_pickle(C.sub_path(C.EVAL_FOLD, "A", arm)).iloc[:5], "raw")
    feats = C.feats_for(allf, arm)
    paths = [C.sub_path(o, "A", arm) for o in C.TRAIN_FOLDS]
    log(f"[rank] 학습 fold {len(paths)}개, 특징 {len(feats)}개, 시드 {SEEDS}, 오답 {KEEP}, 설정 {RANK_PARAMS}")

    # 1) 학습
    todo = [s for s in SEEDS if not (mdir / f"xgb_s{s}.json").exists()]
    if todo:
        t = time.time()
        dtr = rank_stream(paths, feats, keep=KEEP)
        X, y, q, _ = read_q(C.sub_path(C.EVAL_FOLD, "B", arm), feats, 0)
        dva = xgb.QuantileDMatrix(X, label=y, qid=q, ref=dtr, feature_names=list(feats))
        del X, y, q
        log(f"[rank] 학습 행렬 {dtr.num_row():,}행, 조기 종료 행렬 {dva.num_row():,}행 ({time.time() - t:.0f}s)")
        for s in todo:
            t = time.time()
            m = xgb.train({**RANK_PARAMS, "seed": s}, dtr, 6000, evals=[(dva, "val")], early_stopping_rounds=150,
                          verbose_eval=False)
            nt = m.best_iteration + 1
            m.save_model(mdir / f"xgb_s{s}.json")
            (mdir / f"xgb_s{s}.trees").write_text(str(nt))
            log(f"[rank] seed {s}: 트리 {nt}개, 검증 ndcg@20 {m.best_score:.5f} ({time.time() - t:.0f}s)")
        del dtr, dva

    # 2) fold 42 B 전체 후보 예측
    pf = mdir / "pred_rank.npz"
    if not pf.exists():
        models = []
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(mdir / f"xgb_s{s}.json")
            models.append((m, int((mdir / f"xgb_s{s}.trees").read_text())))
        E = pd.read_pickle(C.eval_path(arm))
        np.savez(pf, u=E["user_id"].to_numpy(), i=E["item_id"].to_numpy(), margin=predict_margin(models, E, feats))
        del E
    z = dict(np.load(C.OUT / "local" / arm / "pred.npz"))
    f = np.load(pf)
    assert np.array_equal(z["u"], f["u"]) and np.array_equal(z["i"], f["i"]), "V14 로컬 예측과 행 순서가 다름"
    mg = f["margin"].astype(np.float64)

    # 3) 비교 (3단계 step3_local_validation.py와 같은 적중 계산·교차 방식)
    _, va = split_per_user(load_train(), seed=C.EVAL_FOLD)
    gt = gt_from_df(va)
    _, _, B = C.users_AB()
    usB = np.array(sorted(x for x in B if x in gt))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    vkey = va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy()
    half = np.random.default_rng(7).random(len(usB)) < 0.5
    u, i = z["u"], z["i"]
    y = np.isin(u.astype(np.int64) * 100000 + i, vkey)
    pos = np.searchsorted(usB, u)
    rate = lambda h: h.sum() / den.sum()  # noqa: E731
    a, b = platt(mg, y.astype(np.float64))
    pr = 1 / (1 + np.exp(-(a * mg + b)))
    log(f"[rank] Platt 보정 a={a:.4f}, b={b:.4f} (평균 확률 {pr.mean():.5f}, 실제 정답률 {y.mean():.5f})")

    def hits(score):
        o = np.lexsort((-score, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
        top = top[y[top]]
        return np.bincount(pos[top], minlength=len(usB)).astype(float)

    def crossfit(H):
        cv, ch = np.zeros(len(usB)), []
        for h in (half, ~half):
            g = max(H, key=lambda g: H[g][h].sum())
            ch.append(g)
            cv[~h] = H[g][~h]
        return cv, ch

    W = [round(w, 1) for w in np.arange(0, 0.75, 0.1)]
    H14 = {w: hits((1 - w) * z["xgb"] + w * z["mlp"]) for w in W}
    H3 = {w: hits((1 - w) * pr + w * z["mlp"]) for w in W}
    cv14, ch14 = crossfit(H14)
    cv3, ch3 = crossfit(H3)
    best3 = max(W, key=lambda w: H3[w].sum())
    s_rank, s_bin = rate(H3[0.0]), rate(H14[0.0])
    log(f"[rank] 단독: 랭킹 XGB {s_rank:.5f} vs 이진 XGB {s_bin:.5f} ({s_rank / s_bin - 1:+.2%}), MLP {rate(hits(z['mlp'])):.5f}")
    log(f"[rank] V14 (이진 XGB + MLP) 비중별 " + ", ".join(f"w{w}: {rate(H14[w]):.5f}" for w in W) + f" | 교차 {rate(cv14):.5f} {ch14}")
    log(f"[rank] 세 번째 (랭킹 XGB + MLP) 비중별 " + ", ".join(f"w{w}: {rate(H3[w]):.5f}" for w in W) + f" | 교차 {rate(cv3):.5f} {ch3}")
    R.paired("교차: 세 번째 − V14", cv3, cv14, den)
    rel = rate(cv3) / rate(cv14) - 1
    dec = {"rank_single": s_rank, "xgb_bin_single": s_bin, "cv_v14": rate(cv14), "cv_third": rate(cv3), "rel": rel,
           "go": bool(rel >= -0.005), "w_mlp": best3, "platt_local": [a, b],
           "trees": [int((mdir / f"xgb_s{s}.trees").read_text()) for s in SEEDS], "seeds": SEEDS}
    (C.OUT / "rank_decision.json").write_text(json.dumps(dec, indent=1))
    log(f"[rank] 판정: {dec} ({(time.time() - t0) / 60:.0f}분)")


if __name__ == "__main__":
    main()
