"""Time-decayed asymmetric ItemKNN with a recency-weighted popularity prior."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_ITEMS, N_USERS  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


DAY_MS = 86_400_000.0


def time_weights(train_df, half_life_days):
    if half_life_days <= 0:
        return np.ones(len(train_df), dtype=np.float32)
    # Measure age relative to each user's latest observable interaction. This
    # avoids penalizing users whose activity occurred in an older global era.
    latest = train_df.groupby("user_id")["timestamp"].transform("max")
    age_days = (
        latest.to_numpy(np.float64)
        - train_df["timestamp"].to_numpy(np.float64)
    ) / DAY_MS
    weights = np.exp2(-age_days / half_life_days)
    return np.maximum(weights, 1e-4).astype(np.float32)


def sparse_interaction(train_df, values):
    return sp.csr_matrix(
        (
            np.asarray(values, dtype=np.float32),
            (
                train_df["user_id"].to_numpy(np.int32),
                train_df["item_id"].to_numpy(np.int32),
            ),
        ),
        shape=(N_USERS, N_ITEMS),
    )


def build_time_matrices(train_df, half_life_days):
    weights = time_weights(train_df, half_life_days)
    seen = sparse_interaction(train_df, np.ones(len(train_df), np.float32))
    profile = sparse_interaction(train_df, weights)
    # sqrt weights make pair co-occurrence use the geometric recency product.
    similarity_input = sparse_interaction(train_df, np.sqrt(weights))
    cooccurrence = (similarity_input.T @ similarity_input).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()
    degree = np.asarray(
        similarity_input.power(2).sum(axis=0)
    ).ravel().astype(np.float32)
    degree += 1e-6
    popularity = np.bincount(
        train_df["item_id"].to_numpy(np.int32),
        weights=weights,
        minlength=N_ITEMS,
    ).astype(np.float32)
    popularity = np.log1p(popularity)
    popularity /= max(float(popularity.max()), 1.0)
    return seen, profile, cooccurrence, degree, popularity


def asymmetric_similarity(cooccurrence, degree, alpha):
    left = sp.diags(np.power(degree, -alpha, dtype=np.float32))
    right = sp.diags(
        np.power(degree, -(1.0 - alpha), dtype=np.float32)
    )
    return (left @ cooccurrence @ right).astype(np.float32).tocsr()


def score_fn(profile, similarity, popularity, pop_weight):
    def score(users):
        scores = (profile[users] @ similarity).toarray().astype(
            np.float32, copy=False
        )
        scores /= np.maximum(scores.max(axis=1, keepdims=True), 1e-8)
        scores += pop_weight * popularity[None, :]
        return scores

    return score


def evaluate_setting(
    users,
    gt,
    seen,
    profile,
    similarity,
    popularity,
    pop_weight,
    eval_batch,
):
    recommendations = topk_batched(
        score_fn(profile, similarity, popularity, pop_weight),
        users,
        seen,
        batch=eval_batch,
    )
    return recall_at_k(recommendations, gt)


def tune(train_df, args):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    half_lives = (0.0, 30.0, 90.0, 180.0, 365.0, 730.0, 1460.0)
    alphas = (0.55, 0.65, 0.75, 0.85)
    pop_weights = (0.2, 0.4, 0.6)
    best = (-1.0, 0.0, 0.65, 0.4)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    for half_life in half_lives:
        started = time.time()
        seen, profile, cooccurrence, degree, popularity = (
            build_time_matrices(train_part, half_life)
        )
        for alpha in alphas:
            similarity = asymmetric_similarity(cooccurrence, degree, alpha)
            hits = {weight: 0 for weight in pop_weights}
            for start in range(0, len(users), args.eval_batch):
                batch_users = users[start : start + args.eval_batch]
                base = (profile[batch_users] @ similarity).toarray().astype(
                    np.float32, copy=False
                )
                base /= np.maximum(
                    base.max(axis=1, keepdims=True), 1e-8
                )
                rows = seen[batch_users]
                row_index = np.repeat(
                    np.arange(len(batch_users)), np.diff(rows.indptr)
                )
                for pop_weight in pop_weights:
                    scores = base + pop_weight * popularity[None, :]
                    scores[row_index, rows.indices] = -np.inf
                    top = np.argpartition(-scores, K, axis=1)[:, :K]
                    for row, user in enumerate(batch_users):
                        hits[pop_weight] += len(
                            set(top[row].tolist()) & gt[int(user)]
                        )
            for pop_weight in pop_weights:
                result = hits[pop_weight] / denominator
                print(
                    f"[validation] half_life={half_life:.0f} "
                    f"alpha={alpha:.2f} pop_weight={pop_weight:.2f} "
                    f"Recall@20={result:.5f}"
                )
                if result > best[0]:
                    best = (result, half_life, alpha, pop_weight)
        print(
            f"[half-life] {half_life:.0f} "
            f"time={time.time()-started:.1f}s"
        )
    print(
        f"[best] Recall@20={best[0]:.5f} "
        f"half_life={best[1]:.0f} alpha={best[2]:.2f} "
        f"pop_weight={best[3]:.2f}"
    )
    return best


def evaluate(train_df, args):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    seen, profile, cooccurrence, degree, popularity = build_time_matrices(
        train_part, args.half_life
    )
    similarity = asymmetric_similarity(cooccurrence, degree, args.alpha)
    result = evaluate_setting(
        users,
        gt,
        seen,
        profile,
        similarity,
        popularity,
        args.pop_weight,
        args.eval_batch,
    )
    print(
        f"[validation] split={args.split} half_life={args.half_life:.0f} "
        f"alpha={args.alpha:.2f} pop_weight={args.pop_weight:.2f} "
        f"Recall@20={result:.5f}"
    )
    return result


def create_submission(train_df, args):
    seen, profile, cooccurrence, degree, popularity = build_time_matrices(
        train_df, args.half_life
    )
    similarity = asymmetric_similarity(cooccurrence, degree, args.alpha)
    users = load_test_users()
    recommendations = topk_batched(
        score_fn(profile, similarity, popularity, args.pop_weight),
        users,
        seen,
        batch=args.eval_batch,
    )
    path = save_submission(
        recommendations,
        users,
        "zobbo0408_temporal_itemknn",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--half-life", type=float, default=365.0)
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.half_life < 0:
        raise ValueError("--half-life must be non-negative")
    if args.tune and args.submit:
        raise ValueError("--tune and --submit cannot be used together")
    train = load_train()
    if args.tune:
        _, half_life, alpha, pop_weight = tune(train, args)
        args.half_life = half_life
        args.alpha = alpha
        args.pop_weight = pop_weight
    else:
        evaluate(train, args)
    if args.submit:
        create_submission(train, args)


if __name__ == "__main__":
    main()
