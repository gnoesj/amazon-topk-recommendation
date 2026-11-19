"""RP3beta graph recommender for the Amazon Top-20 competition.

Tune a compact parameter grid:
    python -u scripts/zobbo0408_rp3beta.py --tune --no-submit

Validate one setting:
    python -u scripts/zobbo0408_rp3beta.py --no-submit
"""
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


def row_normalize(matrix: sp.csr_matrix) -> sp.csr_matrix:
    degree = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float32)
    inverse = np.zeros_like(degree)
    nonzero = degree > 0
    inverse[nonzero] = 1.0 / degree[nonzero]
    return (sp.diags(inverse) @ matrix).astype(np.float32).tocsr()


def build_transition(train_df, alpha: float):
    """Build the item-item three-step transition matrix before beta penalty."""
    profile = to_csr(train_df)
    user_to_item = row_normalize(profile)
    item_to_user = row_normalize(profile.T.tocsr())
    if alpha != 1.0:
        user_to_item.data = np.power(user_to_item.data, alpha).astype(np.float32)
        item_to_user.data = np.power(item_to_user.data, alpha).astype(np.float32)
    transition = (item_to_user @ user_to_item).astype(np.float32).tocsr()
    transition.setdiag(0)
    transition.eliminate_zeros()
    item_degree = np.asarray(profile.sum(axis=0)).ravel().astype(np.float32)
    return profile, transition, item_degree


def keep_topk(matrix: sp.csr_matrix, topk: int) -> sp.csr_matrix:
    """Keep only the strongest top-k outgoing item links per row."""
    matrix = matrix.tocsr()
    indices_parts = []
    data_parts = []
    indptr = np.zeros(matrix.shape[0] + 1, dtype=np.int64)
    count = 0
    for row in range(matrix.shape[0]):
        start, end = matrix.indptr[row], matrix.indptr[row + 1]
        row_data = matrix.data[start:end]
        row_indices = matrix.indices[start:end]
        if len(row_data) > topk:
            selected = np.argpartition(row_data, -topk)[-topk:]
            row_data = row_data[selected]
            row_indices = row_indices[selected]
        if len(row_data):
            order = np.argsort(-row_data)
            data_parts.append(row_data[order].astype(np.float32, copy=False))
            indices_parts.append(row_indices[order].astype(np.int32, copy=False))
            count += len(row_data)
        indptr[row + 1] = count
    data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float32)
    indices = (
        np.concatenate(indices_parts) if indices_parts else np.empty(0, dtype=np.int32)
    )
    return sp.csr_matrix((data, indices, indptr), shape=matrix.shape)


def apply_beta_and_topk(
    transition: sp.csr_matrix,
    item_degree: np.ndarray,
    beta: float,
    topk: int,
) -> sp.csr_matrix:
    penalty = np.zeros_like(item_degree, dtype=np.float32)
    nonzero = item_degree > 0
    penalty[nonzero] = np.power(item_degree[nonzero], -beta).astype(np.float32)
    similarity = (transition @ sp.diags(penalty)).astype(np.float32).tocsr()
    similarity.eliminate_zeros()
    return keep_topk(similarity, topk)


def score_fn(profile: sp.csr_matrix, similarity: sp.csr_matrix):
    return lambda users: (profile[users] @ similarity).toarray()


def evaluate_setting(train_part, validation, alpha, beta, topk):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, transition, item_degree = build_transition(train_part, alpha)
    similarity = apply_beta_and_topk(transition, item_degree, beta, topk)
    recs = topk_batched(score_fn(profile, similarity), users, profile)
    score = recall_at_k(recs, gt)
    print(
        f"[validation] alpha={alpha:.2f} beta={beta:.2f} "
        f"topk={topk} Recall@20={score:.5f}"
    )
    return score


def tune(train_part, validation, wide=False, fine=False):
    """Reuse each alpha transition while tuning beta and sparse top-k."""
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    if fine:
        alphas = (0.4, 0.5, 0.6)
        betas = (0.15, 0.2, 0.25)
        topks = (750, 1000, 1500, 2000)
    elif wide:
        # The first grid peaked at minimum alpha/beta and maximum top-k.
        alphas = (0.3, 0.5, 0.7)
        betas = (0.0, 0.1, 0.2, 0.3)
        topks = (200, 500, 1000)
    else:
        alphas = (0.7, 1.0, 1.3)
        betas = (0.3, 0.6, 0.9)
        topks = (50, 100, 200)
    best = (-1.0, 1.0, 0.6, 100)

    for alpha in alphas:
        started = time.time()
        profile, transition, item_degree = build_transition(train_part, alpha)
        for beta in betas:
            penalized = transition @ sp.diags(
                np.where(item_degree > 0, item_degree ** -beta, 0.0).astype(np.float32)
            )
            penalized = penalized.astype(np.float32).tocsr()
            penalized.eliminate_zeros()
            for topk in topks:
                similarity = keep_topk(penalized, topk)
                recs = topk_batched(score_fn(profile, similarity), users, profile)
                score = recall_at_k(recs, gt)
                print(
                    f"[validation] alpha={alpha:.2f} beta={beta:.2f} "
                    f"topk={topk} Recall@20={score:.5f}"
                )
                if score > best[0]:
                    best = (score, alpha, beta, topk)
        print(f"[alpha] {alpha:.2f} time={time.time() - started:.1f}s")

    print(
        f"[best] Recall@20={best[0]:.5f} alpha={best[1]:.2f} "
        f"beta={best[2]:.2f} topk={best[3]}"
    )
    return best


def create_submission(train_df, alpha, beta, topk):
    profile, transition, item_degree = build_transition(train_df, alpha)
    similarity = apply_beta_and_topk(transition, item_degree, beta, topk)
    test_users = load_test_users()
    recs = topk_batched(score_fn(profile, similarity), test_users, profile)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_rp3beta",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--topk", type=int, default=1000)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tune-wide", action="store_true")
    parser.add_argument("--tune-fine", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.alpha <= 0 or args.beta < 0 or args.topk < 1:
        raise ValueError("alpha/topk must be positive and beta must be non-negative")
    train_df = load_train()
    train_part, validation = split_per_user(train_df, mode=args.split)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    tune_modes = sum((args.tune, args.tune_wide, args.tune_fine))
    if tune_modes > 1:
        raise ValueError("use only one of --tune, --tune-wide, and --tune-fine")
    if tune_modes:
        _, alpha, beta, topk = tune(
            train_part,
            validation,
            wide=args.tune_wide,
            fine=args.tune_fine,
        )
    else:
        alpha, beta, topk = args.alpha, args.beta, args.topk
        evaluate_setting(train_part, validation, alpha, beta, topk)

    if not args.no_submit:
        create_submission(train_df, alpha, beta, topk)


if __name__ == "__main__":
    main()
