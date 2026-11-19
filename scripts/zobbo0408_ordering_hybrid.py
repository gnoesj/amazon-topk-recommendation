"""Ordering-artifact recommender blended with the existing ItemKNN hybrid.

The review file is arranged in contiguous user blocks.  Users whose blocks are
near each other receive each other's training items as extra candidates.  This
is competition-specific and should be reported as a non-generalizable feature.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_USERS  # noqa: E402
from src.data import (  # noqa: E402
    load_reviews,
    load_test_users,
    load_train,
    to_csr,
    user_item_sets,
)
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_hybrid import build_similarity, popularity_prior  # noqa: E402


def load_user_order() -> np.ndarray:
    """Return user IDs in first-appearance order from train_reviews.jsonl."""
    reviews = load_reviews(["user_id"])
    order = reviews["user_id"].drop_duplicates().to_numpy(dtype=np.int32)
    if len(order) != N_USERS or len(np.unique(order)) != N_USERS:
        raise ValueError("review ordering does not contain every user exactly once")
    return order


def build_order_neighbors(
    order: np.ndarray,
    window: int,
    decay: float,
    previous_share: float = 0.5,
) -> sp.csr_matrix:
    """Link nearby blocks, optionally weighting previous/next users differently."""
    if not 0.0 <= previous_share <= 1.0:
        raise ValueError("previous_share must be between 0 and 1")
    rows, cols, values = [], [], []
    for distance in range(1, window + 1):
        weight = distance ** -decay
        left, right = order[:-distance], order[distance:]
        rows.extend((left, right))
        cols.extend((right, left))
        values.extend(
            (
                # A user in `left` receives items from the following user.
                np.full(len(left), weight * (1.0 - previous_share), dtype=np.float32),
                # A user in `right` receives items from the preceding user.
                np.full(len(right), weight * previous_share, dtype=np.float32),
            )
        )
    return sp.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N_USERS, N_USERS),
        dtype=np.float32,
    )


def normalize_rows(scores: np.ndarray) -> np.ndarray:
    scores /= np.maximum(scores.max(axis=1, keepdims=True), 1e-8)
    return scores


def make_score_fn(profile, similarity, neighbors, pop, pop_weight, artifact_weight):
    def score(users):
        itemknn = normalize_rows((profile[users] @ similarity).toarray().astype(np.float32))
        ordering = normalize_rows((neighbors[users] @ profile).toarray().astype(np.float32))
        return itemknn + pop_weight * pop[None, :] + artifact_weight * ordering

    return score


def evaluate(
    train_df,
    order,
    split,
    alpha,
    pop_weight,
    window,
    decay,
    artifact_weight,
    previous_share,
):
    train_part, validation = split_per_user(train_df, mode=split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, similarity = build_similarity(train_part, alpha)
    neighbors = build_order_neighbors(order, window, decay, previous_share)
    recs = topk_batched(
        make_score_fn(
            profile,
            similarity,
            neighbors,
            popularity_prior(train_part),
            pop_weight,
            artifact_weight,
        ),
        users,
        profile,
    )
    score = recall_at_k(recs, gt)
    print(
        f"[validation] split={split} window={window} decay={decay:.2f} "
        f"artifact_weight={artifact_weight:.2f} previous_share={previous_share:.2f} "
        f"Recall@20={score:.5f}"
    )
    return score


def tune(train_df, order, split, alpha, pop_weight, eval_batch, wide=False):
    """Tune window, distance decay, and artifact blend weight symmetrically."""
    train_part, validation = split_per_user(train_df, mode=split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, similarity = build_similarity(train_part, alpha)
    pop = popularity_prior(train_part)
    # Preliminary runs showed that ordering is useful only as a weak signal.
    # Search small weights densely instead of letting the artifact dominate.
    if wide:
        # The first search peaked at its largest window and smallest decay,
        # so extend both boundaries before concluding that it is optimal.
        windows = (10, 15, 20, 30, 50, 100)
        decays = (0.0, 0.25, 0.5)
        artifact_weights = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    else:
        windows = (3, 5, 7, 10)
        decays = (0.5, 1.0, 1.5)
        artifact_weights = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
    best = (-1.0, 0, 1.0, 0.0)

    for decay in decays:
        for window in windows:
            started = time.time()
            neighbors = build_order_neighbors(order, window, decay, previous_share=0.5)
            hits = {weight: 0 for weight in artifact_weights}
            for start in range(0, len(users), eval_batch):
                batch_users = users[start : start + eval_batch]
                base = normalize_rows(
                    (profile[batch_users] @ similarity).toarray().astype(np.float32)
                )
                base += pop_weight * pop[None, :]
                ordering = normalize_rows(
                    (neighbors[batch_users] @ profile).toarray().astype(np.float32)
                )
                rows = profile[batch_users]
                row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
                for weight in artifact_weights:
                    scores = base + weight * ordering
                    scores[row_index, rows.indices] = -np.inf
                    top = np.argpartition(-scores, K, axis=1)[:, :K]
                    for row, user_id in enumerate(batch_users):
                        hits[weight] += len(set(top[row].tolist()) & gt[int(user_id)])

            for weight in artifact_weights:
                recall = hits[weight] / denominator
                print(
                    f"[validation] window={window:>2} decay={decay:.2f} "
                    f"artifact_weight={weight:.2f} Recall@20={recall:.5f}"
                )
                if recall > best[0]:
                    best = (recall, window, decay, weight)
            print(
                f"[setting] window={window} decay={decay:.2f} "
                f"time={time.time() - started:.1f}s"
            )

    print(
        f"[best] Recall@20={best[0]:.5f} window={best[1]} decay={best[2]:.2f} "
        f"artifact_weight={best[3]:.2f}"
    )
    return best


def tune_direction(
    train_df,
    order,
    split,
    alpha,
    pop_weight,
    window,
    decay,
    artifact_weight,
):
    """Compare how much the preceding versus following user should contribute."""
    shares = (0.0, 0.25, 0.5, 0.75, 1.0)
    results = []
    for share in shares:
        score = evaluate(
            train_df,
            order,
            split,
            alpha,
            pop_weight,
            window,
            decay,
            artifact_weight,
            share,
        )
        results.append((score, share))
    best = max(results)
    print(f"[best-direction] Recall@20={best[0]:.5f} previous_share={best[1]:.2f}")
    return best


def create_submission(
    train_df,
    order,
    alpha,
    pop_weight,
    window,
    decay,
    artifact_weight,
    previous_share,
):
    profile, similarity = build_similarity(train_df, alpha)
    neighbors = build_order_neighbors(order, window, decay, previous_share)
    test_users = load_test_users()
    recs = topk_batched(
        make_score_fn(
            profile,
            similarity,
            neighbors,
            popularity_prior(train_df),
            pop_weight,
            artifact_weight,
        ),
        test_users,
        profile,
    )
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_ordering_hybrid",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--artifact-weight", type=float, default=0.4)
    parser.add_argument("--previous-share", type=float, default=0.5)
    parser.add_argument("--split", choices=("random", "temporal"), default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tune-wide", action="store_true")
    parser.add_argument("--tune-direction", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    args = parser.parse_args()

    train_df = load_train()
    order = load_user_order()
    tune_modes = sum((args.tune, args.tune_wide, args.tune_direction))
    if tune_modes > 1:
        parser.error("use only one of --tune, --tune-wide, and --tune-direction")

    if args.tune or args.tune_wide:
        _, window, decay, artifact_weight = tune(
            train_df,
            order,
            args.split,
            args.alpha,
            args.pop_weight,
            args.eval_batch,
            wide=args.tune_wide,
        )
        previous_share = 0.5
    elif args.tune_direction:
        window, decay, artifact_weight = args.window, args.decay, args.artifact_weight
        _, previous_share = tune_direction(
            train_df,
            order,
            args.split,
            args.alpha,
            args.pop_weight,
            window,
            decay,
            artifact_weight,
        )
    else:
        window, decay = args.window, args.decay
        artifact_weight, previous_share = args.artifact_weight, args.previous_share
        evaluate(
            train_df,
            order,
            args.split,
            args.alpha,
            args.pop_weight,
            window,
            decay,
            artifact_weight,
            previous_share,
        )

    if not args.no_submit:
        create_submission(
            train_df,
            order,
            args.alpha,
            args.pop_weight,
            window,
            decay,
            artifact_weight,
            previous_share,
        )


if __name__ == "__main__":
    main()
