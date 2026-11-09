"""인기순 baseline: 로컬 검증 -> 전체 train으로 재학습 -> 제출 파일 생성.

새 모델을 만들 때 이 파일을 복사해서 `make_score_fn`만 바꾸면 됩니다.

    python scripts/baseline_popularity.py            # 검증 + 제출 파일 생성
    python scripts/baseline_popularity.py --no-submit
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def make_score_fn(train_df):
    """모델 학습 -> score_fn(user_ids) 반환. 여기를 바꿔서 새 모델을 만드세요."""
    pop = np.bincount(train_df["item_id"], minlength=N_ITEMS).astype(np.float32)
    return lambda users: np.broadcast_to(pop, (len(users), N_ITEMS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()

    train = load_train()

    # 1) 로컬 검증
    tr, va = split_per_user(train)
    gt = gt_from_df(va)
    recs = topk_batched(make_score_fn(tr), np.fromiter(gt.keys(), dtype=np.int32), to_csr(tr))
    print(f"[local] Recall@20 = {recall_at_k(recs, gt):.5f}  (val users {len(gt):,}, val rows {len(va):,})")

    # 2) 전체 train으로 다시 학습해서 제출 파일 생성
    if not args.no_submit:
        test_users = load_test_users()
        recs = topk_batched(make_score_fn(train), test_users, to_csr(train))
        save_submission(recs, test_users, "popularity", seen=user_item_sets(train))


if __name__ == "__main__":
    main()
