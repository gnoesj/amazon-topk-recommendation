"""로컬 검증용 분할: 유저별로 interaction의 약 10%를 랜덤하게 떼어냅니다.

팀원 모두 같은 SEED/VAL_RATIO를 쓰면 로컬 점수를 서로 비교할 수 있습니다.
"""
import numpy as np
import pandas as pd

from .config import SEED, VAL_RATIO


def split_per_user(df: pd.DataFrame, val_ratio: float = VAL_RATIO, seed: int = SEED):
    """반환: (train_part, val_part).

    유저당 val 개수 = max(1, round(n * val_ratio)), 단 train에 최소 1개는 남깁니다.
    """
    shuffled = df.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby("user_id").cumcount().to_numpy()
    n = shuffled.groupby("user_id")["item_id"].transform("size").to_numpy()
    n_val = np.minimum(np.maximum(1, np.round(n * val_ratio)), n - 1)
    is_val = rank < n_val
    tr = shuffled[~is_val].sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    va = shuffled[is_val].sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return tr, va
