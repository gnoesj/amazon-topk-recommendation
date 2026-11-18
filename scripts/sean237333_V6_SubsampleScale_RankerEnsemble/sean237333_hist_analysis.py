"""분석 (최상윤) — 이력 길이별 후보 생성 실패 vs 랭킹 실패 구분.

B1 유저 × fold 42·1·2 (서로 다른 숨긴 정답). 랭커 점수는 exp8 캐시(A 유저로만 학습한 xgb 3시드 평균).
구간별: 정답 수·비중, 후보 Recall(후보 안 정답 / 정답), 최종 Recall@20, 후보 밖 정답 수,
후보 안이지만 top-20 밖 정답 수(21~50위 / 51위 이하로 나눔), 출처별로 후보 밖 정답을 줄일 여지.

    python .../sean237333_hist_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup, split_b, user_rank  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (42, 1, 2)
BINS = [10, 12, 14, 18, 25, 40, 10_000]
LABELS = ["11-12", "13-14", "15-18", "19-25", "26-40", "41+"]


def main():
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    rows = []
    for o in FOLDS:
        tr, va = split_per_user(train, seed=o)
        gt = gt_from_df(va)
        hist = tr.groupby("user_id").size()
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        z = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}.npz")
        pred = np.mean([z[f"xgb{j}"] for j in range(3)], axis=0)
        u = FB["user_id"].to_numpy()
        r = user_rank(u, pred)
        y = FB["y"].to_numpy() > 0
        d = pd.DataFrame({"u": u[y], "r": r[y]})
        g = d.groupby("u")["r"]
        stat = pd.DataFrame({
            "in_cand": g.size(),
            "top20": g.apply(lambda s: int((s <= K).sum())),
            "r21_50": g.apply(lambda s: int(((s > K) & (s <= 50)).sum())),
            "r51p": g.apply(lambda s: int((s > 50).sum())),
        }).reindex(B1, fill_value=0)
        stat["n_gt"] = [len(gt.get(x, ())) for x in B1]
        stat["den"] = np.minimum(stat["n_gt"], K)
        stat["hist"] = hist.reindex(B1).to_numpy()
        stat["fold"] = o
        rows.append(stat)
        log(f"fold {o} 완료")
    S = pd.concat(rows)
    S["bin"] = pd.cut(S["hist"], BINS, labels=LABELS)
    G = S.groupby("bin", observed=True).agg(users=("n_gt", "size"), n_gt=("n_gt", "sum"), den=("den", "sum"),
                                            in_cand=("in_cand", "sum"), top20=("top20", "sum"),
                                            r21_50=("r21_50", "sum"), r51p=("r51p", "sum"))
    G["유저 비중"] = G["users"] / G["users"].sum()
    G["정답 비중"] = G["n_gt"] / G["n_gt"].sum()
    G["후보 Recall"] = G["in_cand"] / G["n_gt"]
    G["Recall@20"] = G["top20"] / G["den"]
    G["후보 밖"] = G["n_gt"] - G["in_cand"]
    G["후보 안·top20 밖"] = G["in_cand"] - G["top20"]
    G["후보 안 정답의 top20 비율"] = G["top20"] / G["in_cand"]
    G["전체 손실 중 후보 밖 몫"] = G["후보 밖"] / (G["후보 밖"].sum() + G["후보 안·top20 밖"].sum())
    G["전체 손실 중 랭킹 몫"] = G["후보 안·top20 밖"] / (G["후보 밖"].sum() + G["후보 안·top20 밖"].sum())
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    log("== 이력 길이별 (B1 × 3 fold)\n" + G.round(4).to_string())
    tot = G.sum(numeric_only=True)
    log(f"전체: 정답 {tot['n_gt']:,.0f}, 후보 Recall {tot['in_cand'] / tot['n_gt']:.4f}, Recall@20 "
        f"{tot['top20'] / tot['den']:.5f}, 후보 밖 {tot['n_gt'] - tot['in_cand']:,.0f}, 후보 안·top20 밖 "
        f"{tot['in_cand'] - tot['top20']:,.0f} (21~50위 {tot['r21_50']:,.0f}, 51위 이하 {tot['r51p']:,.0f})")
    G.to_csv(OUTPUT_DIR / "sean237333_hist_analysis.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
