"""로컬 검증용 분할: 유저별로 interaction의 약 10%를 떼어냅니다.

팀원 모두 같은 SEED/VAL_RATIO를 쓰면 로컬 점수를 서로 비교할 수 있습니다.

mode
- "random"   (기본값): 유저별 10%를 랜덤하게 떼어냄
- "temporal": 유저별 가장 최근 10%를 떼어냄
리더보드 정답이 어느 방식에 가까운지는 scripts/sean237333_probe_split.py로 판별합니다.
"""
import numpy as np
import pandas as pd

from .config import SEED, VAL_RATIO

MODES = ("random", "temporal")


def split_per_user(df: pd.DataFrame, val_ratio: float = VAL_RATIO, seed: int = SEED, mode: str = "random"):
    """반환: (train_part, val_part).

    유저당 val 개수 = max(1, round(n * val_ratio)), 단 train에 최소 1개는 남깁니다.
    """
    if mode not in MODES:
        raise ValueError(f"mode는 {MODES} 중 하나여야 합니다: {mode!r}")
    if mode == "random":
        ordered = df.sample(frac=1.0, random_state=seed)
    else:
        # 유저 안에서 최신순으로 정렬 → 앞쪽(가장 최근) n_val개가 val
        ordered = df.sort_values(["user_id", "timestamp"], ascending=[True, False], kind="mergesort")
    rank = ordered.groupby("user_id").cumcount().to_numpy()
    n = ordered.groupby("user_id")["item_id"].transform("size").to_numpy()
    n_val = np.minimum(np.maximum(1, np.round(n * val_ratio)), n - 1)
    is_val = rank < n_val
    tr = ordered[~is_val].sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    va = ordered[is_val].sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return tr, va
