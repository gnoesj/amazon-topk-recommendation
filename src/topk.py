"""점수 행렬 -> 유저별 Top-K 추천 (이미 본 아이템 제외).

어떤 모델이든 `score_fn(user_ids) -> (len(user_ids), N_ITEMS) 점수 배열`만 만들면
이 함수로 추천 리스트를 얻을 수 있습니다. (EASE, ItemKNN, LightGCN 등 공통)
"""
import numpy as np
import scipy.sparse as sp

from .config import K


def topk_batched(score_fn, users, seen: sp.csr_matrix, k: int = K, batch: int = 1024) -> dict[int, list[int]]:
    users = np.asarray(users)
    out = {}
    for start in range(0, len(users), batch):
        ub = users[start:start + batch]
        S = np.array(score_fn(ub), dtype=np.float32, copy=True)
        rows = seen[ub]
        S[np.repeat(np.arange(len(ub)), np.diff(rows.indptr)), rows.indices] = -np.inf
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
        top = np.take_along_axis(idx, order, axis=1)
        out.update(zip(ub.tolist(), top.tolist()))
    return out
