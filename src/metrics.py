"""대회 공식 지표: 전체 합산(micro) Recall@K.

    Recall@K = sum_u |TopK_u ∩ GT_u| / sum_u min(|GT_u|, K)

유저별 recall의 평균이 아닙니다. 정답이 많은 유저일수록 비중이 큽니다.
"""
import pandas as pd

from .config import K


def recall_at_k(recs: dict[int, list[int]], gt: dict[int, set[int]], k: int = K) -> float:
    hits = denom = 0
    for u, g in gt.items():
        if not g:
            continue
        hits += len(set(recs.get(u, [])[:k]) & g)
        denom += min(len(g), k)
    return hits / denom if denom else 0.0


def gt_from_df(df: pd.DataFrame) -> dict[int, set[int]]:
    return df.groupby("user_id")["item_id"].apply(set).to_dict()
