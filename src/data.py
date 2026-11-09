"""데이터 로딩 유틸.

주의: train_reviews.jsonl은 데이터 설명과 달리 train.csv와 행 순서가 다릅니다.
(user_id, item_id) 쌍 집합은 동일하고 중복이 없으므로, 반드시 이 두 키로 merge 하세요.
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import DATA_DIR, N_ITEMS, N_USERS


def load_train() -> pd.DataFrame:
    """user_id, item_id, rating(1~5), timestamp(ms)."""
    return pd.read_csv(
        DATA_DIR / "train.csv",
        dtype={"user_id": "int32", "item_id": "int32", "rating": "int8", "timestamp": "int64"},
    )


def load_test_users() -> np.ndarray:
    return pd.read_csv(DATA_DIR / "test.csv")["user_id"].to_numpy(dtype=np.int32)


def _read_jsonl(path, columns=None) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows.append({c: d.get(c) for c in columns} if columns else d)
    return pd.DataFrame(rows)


def load_item_meta(columns=None) -> pd.DataFrame:
    """아이템 메타데이터 (56MB). 필요한 컬럼만 지정하면 메모리를 아낄 수 있습니다.

    columns 예: ["item_id", "title", "categories", "store", "price", "details"]
    details(dict)에는 'Department', 'Date First Available' 등이 들어 있습니다.
    """
    if columns and "item_id" not in columns:
        columns = ["item_id", *columns]
    df = _read_jsonl(DATA_DIR / "item_meta.jsonl", columns)
    return df.sort_values("item_id").reset_index(drop=True)


def load_reviews(columns=None) -> pd.DataFrame:
    """리뷰 텍스트 (196MB). train과는 (user_id, item_id)로 merge 하세요."""
    if columns:
        columns = list(dict.fromkeys(["user_id", "item_id", *columns]))
    return _read_jsonl(DATA_DIR / "train_reviews.jsonl", columns)


def to_csr(df: pd.DataFrame, values=None) -> sp.csr_matrix:
    """interaction DataFrame -> (N_USERS x N_ITEMS) 희소 행렬. 기본값은 1(implicit)."""
    v = np.ones(len(df), dtype=np.float32) if values is None else np.asarray(values, dtype=np.float32)
    return sp.csr_matrix(
        (v, (df["user_id"].to_numpy(), df["item_id"].to_numpy())), shape=(N_USERS, N_ITEMS)
    )


def user_item_sets(df: pd.DataFrame) -> dict[int, set[int]]:
    return df.groupby("user_id")["item_id"].apply(set).to_dict()
