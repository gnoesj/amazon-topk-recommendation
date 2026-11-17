"""실험 6 (최상윤) — 사용자·상품 교차 feature (기존에 없는 것만).

기존에 있는 것: u_n(이력 길이), u_span(활동 기간), u_sameday, u_rating, i_pop, price_ratio → 제외.
새로 넣는 것 (모두 그 fold의 관측 이력 tr만으로 계산, 숨긴 정답 미사용):
  u_pop_mean   사용자가 산 상품들의 평균 log 인기도 (인기 상품 위주인지 틈새 위주인지)
  u_pop_std    그 인기도의 편차
  ui_pop_gap   후보 인기도(i_pop) − u_pop_mean (사용자 평소 성향보다 얼마나 인기/비인기한 상품인지)
  u_txt_conc   구매 상품 텍스트 임베딩(bge)의 평균 벡터 길이 (취향이 한쪽에 몰렸는지, 1에 가까울수록 집중)
근거 (분석 1-1): 이력 길이별 성능 차이 → 사용자 성향에 따라 어떤 모델 점수를 믿을지가 다를 수 있다.

    python .../sean237333_exp6.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import FOLDS, ROUNDS, hits, setup, split_b, xgb_models  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

NEW = ["u_pop_mean", "u_pop_std", "ui_pop_gap", "u_txt_conc"]


def user_stats(tr, E):
    """tr(그 fold의 관측 이력)만으로 사용자 통계를 만든다."""
    lp = np.log1p(np.bincount(tr["item_id"], minlength=N_ITEMS)).astype(np.float32)
    v = lp[tr["item_id"].to_numpy()]
    g = pd.DataFrame({"u": tr["user_id"].to_numpy(), "v": v}).groupby("u")["v"]
    mean = g.mean().reindex(range(N_USERS)).to_numpy(np.float32)
    std = g.std().fillna(0).reindex(range(N_USERS)).to_numpy(np.float32)
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    acc = np.zeros((N_USERS, En.shape[1]), np.float32)
    np.add.at(acc, tr["user_id"].to_numpy(), En[tr["item_id"].to_numpy()])
    cnt = np.bincount(tr["user_id"], minlength=N_USERS).astype(np.float32)[:, None]
    conc = np.linalg.norm(acc / np.maximum(cnt, 1), axis=1).astype(np.float32)
    return mean, std, conc


def add_cross(F, stats):
    mean, std, conc = stats
    u = F["user_id"].to_numpy()
    F["u_pop_mean"] = mean[u]
    F["u_pop_std"] = std[u]
    F["ui_pop_gap"] = (F["i_pop"].to_numpy() - mean[u]).astype(np.float32)
    F["u_txt_conc"] = conc[u]
    return F


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, gt, usB, den, parts, evalB = setup()
    B1, _ = split_b(usB)
    train = load_train()
    E = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    stats = {o: user_stats(split_per_user(train, seed=o)[0], E) for o in FOLDS}
    # 학습: fold별 파일에 그 fold의 tr로 만든 통계를 붙인다 (parts는 FOLDS 순서)
    Fs = [add_cross(pd.read_pickle(q), stats[o]) for o, q in zip(FOLDS, parts)]
    F = pd.concat(Fs, ignore_index=True)
    del Fs
    assert len(np.intersect1d(F["user_id"].unique(), usB)) == 0, "평가 유저가 학습에 포함됨 — 누수"
    FB = R.load(evalB)
    FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
    FB = add_cross(FB, stats[FOLDS[0]])  # 평가 프레임은 fold 42
    gt1 = {u: gt[u] for u in B1}
    den1 = np.array([min(len(gt1[u]), K) for u in B1], np.float64)
    uB, iB = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
    base = [c for c in R.feats_of(FB.iloc[:5], "raw") if c not in NEW]
    feats = base + NEW
    p0 = np.mean([R.predict(m, FB, base, ROUNDS) for m in xgb_models(F, base, "xgb_raw_A")], axis=0)
    h0 = hits(uB, iB, p0, gt1, B1)
    log(f"준비 {time.time() - t0:.0f}s | 기준점 B1 Recall@20 {h0.sum() / den1.sum():.5f}  (기록 0.07830)")
    t = time.time()
    models = xgb_models(F, feats, "exp6_cross")
    del F
    preds = [R.predict(m, FB, feats, ROUNDS) for m in models]
    hs = [hits(uB, iB, p, gt1, B1) for p in preds]
    h = hits(uB, iB, np.mean(preds, axis=0), gt1, B1)
    imp = pd.Series(models[0].get_score(importance_type="total_gain")).reindex(feats).fillna(0)
    imp = imp / imp.sum()
    log(f"[교차 feature] 시드별 " + " / ".join(f"{x.sum() / den1.sum():.5f}" for x in hs)
        + f" | 평균 예측 {h.sum() / den1.sum():.5f} | 새 feature 중요도 " + ", ".join(f"{c} {imp[c]:.3f}" for c in NEW)
        + f" | {time.time() - t:.0f}s")
    paired("교차 feature − 기준점", h, h0, den1)
    np.save(OUTPUT_DIR / "sean237333_hitsB1_exp6.npy", np.stack([B1, h, den1]))
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
