"""BM25-weighted ItemKNN for implicit recommendation."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_rp3beta import keep_topk  # noqa: E402


def bm25_weight_item_user(profile: sp.csr_matrix, k1: float, b: float) -> sp.csr_matrix:
    """BM25-weight the item-user matrix to reduce activity/popularity bias."""
    matrix = profile.T.tocoo().astype(np.float32)
    n_items, n_users = matrix.shape
    user_frequency = np.bincount(matrix.col, minlength=n_users).astype(np.float32)
    inverse_user_frequency = np.log(float(n_items)) - np.log1p(user_frequency)

    item_length = np.bincount(
        matrix.row, weights=matrix.data, minlength=n_items
    ).astype(np.float32)
    average_length = max(float(item_length.mean()), 1e-8)
    length_norm = (1.0 - b) + b * item_length / average_length
    matrix.data = (
        matrix.data
        * (k1 + 1.0)
        / (k1 * length_norm[matrix.row] + matrix.data)
        * inverse_user_frequency[matrix.col]
    ).astype(np.float32)
    return matrix.tocsr()


def build_model(train_df, k1: float, b: float, topk: int):
    profile = to_csr(train_df)
    weighted = bm25_weight_item_user(profile, k1, b)
    similarity = (weighted @ weighted.T).astype(np.float32).tocsr()
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    similarity = keep_topk(similarity, topk)
    return profile, similarity


def score_fn(profile, similarity):
    return lambda users: (profile[users] @ similarity).toarray()


def evaluate_setting(train_part, validation, k1, b, topk):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, similarity = build_model(train_part, k1, b, topk)
    recs = topk_batched(score_fn(profile, similarity), users, profile)
    result = recall_at_k(recs, gt)
    print(f"[validation] k1={k1:.0f} b={b:.2f} topk={topk} Recall@20={result:.5f}")
    return result


def tune(train_part, validation, wide=False):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    if wide:
        k1_values = (1.0, 5.0, 10.0)
        b_values = (0.0, 0.1, 0.2, 0.3)
        topks = (500, 1000, 2000)
    else:
        k1_values = (10.0, 50.0, 100.0)
        b_values = (0.3, 0.6, 0.9)
        topks = (100, 300, 500)
    best = (-1.0, 100.0, 0.6, 300)

    profile = to_csr(train_part)
    for k1 in k1_values:
        for b in b_values:
            started = time.time()
            weighted = bm25_weight_item_user(profile, k1, b)
            full_similarity = (weighted @ weighted.T).astype(np.float32).tocsr()
            full_similarity.setdiag(0)
            full_similarity.eliminate_zeros()
            for topk in topks:
                similarity = keep_topk(full_similarity, topk)
                recs = topk_batched(score_fn(profile, similarity), users, profile)
                result = recall_at_k(recs, gt)
                print(
                    f"[validation] k1={k1:.0f} b={b:.2f} topk={topk} "
                    f"Recall@20={result:.5f}"
                )
                if result > best[0]:
                    best = (result, k1, b, topk)
            print(f"[setting] k1={k1:.0f} b={b:.2f} time={time.time() - started:.1f}s")

    print(
        f"[best] Recall@20={best[0]:.5f} k1={best[1]:.0f} "
        f"b={best[2]:.2f} topk={best[3]}"
    )
    return best


def tune_topk_limit(train_part, validation, k1, b):
    """Hold BM25 fixed and measure the ceiling as item neighbors increase."""
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile = to_csr(train_part)
    weighted = bm25_weight_item_user(profile, k1, b)
    full_similarity = (weighted @ weighted.T).astype(np.float32).tocsr()
    full_similarity.setdiag(0)
    full_similarity.eliminate_zeros()
    topks = (2000, 3000, 5000, 10000, full_similarity.shape[1] - 1)
    best = (-1.0, topks[0])
    print(f"[similarity] nnz={full_similarity.nnz:,}")
    for topk in topks:
        started = time.time()
        similarity = keep_topk(full_similarity, topk)
        recs = topk_batched(score_fn(profile, similarity), users, profile)
        result = recall_at_k(recs, gt)
        print(
            f"[validation] k1={k1:.0f} b={b:.2f} topk={topk} "
            f"Recall@20={result:.5f} time={time.time() - started:.1f}s"
        )
        if result > best[0]:
            best = (result, topk)
    print(
        f"[best-topk] Recall@20={best[0]:.5f} k1={k1:.0f} "
        f"b={b:.2f} topk={best[1]}"
    )
    return best


def create_submission(train_df, k1, b, topk):
    profile, similarity = build_model(train_df, k1, b, topk)
    test_users = load_test_users()
    recs = topk_batched(score_fn(profile, similarity), test_users, profile)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_bm25_itemknn",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k1", type=float, default=1.0)
    parser.add_argument("--b", type=float, default=0.1)
    parser.add_argument("--topk", type=int, default=19546)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tune-wide", action="store_true")
    parser.add_argument("--tune-topk", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.k1 <= 0 or not 0 <= args.b <= 1 or args.topk < 1:
        raise ValueError("k1/topk must be positive and b must be between 0 and 1")
    train_df = load_train()
    train_part, validation = split_per_user(train_df, mode=args.split)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    tune_modes = sum((args.tune, args.tune_wide, args.tune_topk))
    if tune_modes > 1:
        raise ValueError("use only one tuning mode")
    if args.tune_topk:
        _, topk = tune_topk_limit(train_part, validation, args.k1, args.b)
        k1, b = args.k1, args.b
    elif args.tune or args.tune_wide:
        _, k1, b, topk = tune(train_part, validation, wide=args.tune_wide)
    else:
        k1, b, topk = args.k1, args.b, args.topk
        evaluate_setting(train_part, validation, k1, b, topk)
    if not args.no_submit:
        create_submission(train_df, k1, b, topk)


if __name__ == "__main__":
    main()
