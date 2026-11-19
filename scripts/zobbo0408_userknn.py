"""Memory-safe cosine UserKNN with optional inverse-item-frequency weighting."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_ITEMS, N_USERS  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def similarity_input(profile, iuf_power):
    if iuf_power <= 0:
        return profile
    item_frequency = np.asarray((profile > 0).sum(axis=0)).ravel()
    inverse_frequency = np.log1p(
        N_USERS / np.maximum(item_frequency, 1)
    ).astype(np.float32)
    weights = np.power(inverse_frequency, iuf_power).astype(np.float32)
    return (profile @ sp.diags(weights)).tocsr()


def find_neighbors(profile, max_neighbors, iuf_power, n_jobs):
    weighted = similarity_input(profile, iuf_power)
    model = NearestNeighbors(
        n_neighbors=max_neighbors + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=n_jobs,
    )
    started = time.time()
    model.fit(weighted)
    distances, indices = model.kneighbors(weighted, return_distance=True)
    cleaned_indices = np.empty((N_USERS, max_neighbors), dtype=np.int32)
    cleaned_similarity = np.empty((N_USERS, max_neighbors), dtype=np.float32)
    for user in range(N_USERS):
        valid = indices[user] != user
        user_indices = indices[user, valid][:max_neighbors]
        user_similarity = (1.0 - distances[user, valid])[:max_neighbors]
        if len(user_indices) != max_neighbors:
            raise RuntimeError(f"Not enough neighbors for user {user}")
        cleaned_indices[user] = user_indices
        cleaned_similarity[user] = np.maximum(user_similarity, 0.0)
    print(
        f"[neighbors] iuf_power={iuf_power:.2f} max_k={max_neighbors} "
        f"time={time.time()-started:.1f}s"
    )
    return cleaned_indices, cleaned_similarity


def neighbor_matrix(indices, similarity, neighbors):
    selected_indices = indices[:, :neighbors]
    selected_similarity = similarity[:, :neighbors]
    # Normalize each user's neighbor contribution to reduce activity bias.
    selected_similarity = selected_similarity / np.maximum(
        selected_similarity.sum(axis=1, keepdims=True), 1e-8
    )
    rows = np.repeat(np.arange(N_USERS, dtype=np.int32), neighbors)
    return sp.csr_matrix(
        (
            selected_similarity.ravel(),
            (rows, selected_indices.ravel()),
        ),
        shape=(N_USERS, N_USERS),
    )


def popularity_prior(train_df):
    popularity = np.bincount(
        train_df["item_id"], minlength=N_ITEMS
    ).astype(np.float32)
    popularity = np.log1p(popularity)
    return popularity / max(float(popularity.max()), 1.0)


def score_fn(profile, neighbors, popularity, pop_weight):
    def score(users):
        scores = (neighbors[users] @ profile).toarray().astype(
            np.float32, copy=False
        )
        scores /= np.maximum(scores.max(axis=1, keepdims=True), 1e-8)
        scores += pop_weight * popularity[None, :]
        return scores

    return score


def evaluate_weights(
    users,
    gt,
    profile,
    neighbor_weights,
    popularity,
    pop_weights,
    eval_batch,
):
    denominator = sum(min(len(items), K) for items in gt.values())
    hits = {weight: 0 for weight in pop_weights}
    for start in range(0, len(users), eval_batch):
        batch_users = users[start : start + eval_batch]
        base = (neighbor_weights[batch_users] @ profile).toarray().astype(
            np.float32, copy=False
        )
        base /= np.maximum(base.max(axis=1, keepdims=True), 1e-8)
        rows = profile[batch_users]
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
    return {
        weight: hits[weight] / denominator for weight in pop_weights
    }


def tune(train_df, args):
    train_part, validation = split_per_user(train_df, mode=args.split)
    profile = to_csr(train_part)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    popularity = popularity_prior(train_part)
    if args.tune_fine:
        iuf_powers = (0.3, 0.4, 0.5, 0.6, 0.7)
        neighbor_values = (650, 700, 750, 800, 850, 900, 1000)
        pop_weights = (0.0,)
    elif args.tune_neighbors:
        iuf_powers = (0.5,)
        neighbor_values = (400, 600, 800, 1200, 1600)
        pop_weights = (0.0,)
    else:
        iuf_powers = (0.0, 0.5, 1.0)
        neighbor_values = (25, 50, 100, 200, 400)
        pop_weights = (0.0, 0.1, 0.2, 0.4)
    best = (-1.0, 0.0, 100, 0.0)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    for iuf_power in iuf_powers:
        indices, similarity = find_neighbors(
            profile, max(neighbor_values), iuf_power, args.n_jobs
        )
        for neighbors in neighbor_values:
            started = time.time()
            weights = neighbor_matrix(indices, similarity, neighbors)
            results = evaluate_weights(
                users,
                gt,
                profile,
                weights,
                popularity,
                pop_weights,
                args.eval_batch,
            )
            for pop_weight, result in results.items():
                print(
                    f"[validation] iuf_power={iuf_power:.2f} "
                    f"neighbors={neighbors} pop_weight={pop_weight:.2f} "
                    f"Recall@20={result:.5f}"
                )
                if result > best[0]:
                    best = (result, iuf_power, neighbors, pop_weight)
            print(
                f"[setting] iuf_power={iuf_power:.2f} "
                f"neighbors={neighbors} time={time.time()-started:.1f}s"
            )
    print(
        f"[best] Recall@20={best[0]:.5f} iuf_power={best[1]:.2f} "
        f"neighbors={best[2]} pop_weight={best[3]:.2f}"
    )
    return best


def evaluate(train_df, args):
    train_part, validation = split_per_user(train_df, mode=args.split)
    profile = to_csr(train_part)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    indices, similarity = find_neighbors(
        profile, args.neighbors, args.iuf_power, args.n_jobs
    )
    weights = neighbor_matrix(indices, similarity, args.neighbors)
    recommendations = topk_batched(
        score_fn(
            profile,
            weights,
            popularity_prior(train_part),
            args.pop_weight,
        ),
        users,
        profile,
        batch=args.eval_batch,
    )
    result = recall_at_k(recommendations, gt)
    print(
        f"[validation] UserKNN Recall@20={result:.5f} "
        f"iuf_power={args.iuf_power:.2f} neighbors={args.neighbors} "
        f"pop_weight={args.pop_weight:.2f}"
    )
    return result


def create_submission(train_df, args):
    profile = to_csr(train_df)
    indices, similarity = find_neighbors(
        profile, args.neighbors, args.iuf_power, args.n_jobs
    )
    weights = neighbor_matrix(indices, similarity, args.neighbors)
    users = load_test_users()
    recommendations = topk_batched(
        score_fn(
            profile,
            weights,
            popularity_prior(train_df),
            args.pop_weight,
        ),
        users,
        profile,
        batch=args.eval_batch,
    )
    path = save_submission(
        recommendations,
        users,
        "zobbo0408_userknn",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iuf-power", type=float, default=0.5)
    parser.add_argument("--neighbors", type=int, default=100)
    parser.add_argument("--pop-weight", type=float, default=0.1)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument(
        "--tune-neighbors",
        action="store_true",
        help="Tune 400-1600 neighbors with iuf_power=0.5 and pop_weight=0",
    )
    parser.add_argument(
        "--tune-fine",
        action="store_true",
        help="Fine-tune 650-1000 neighbors and iuf_power 0.3-0.7",
    )
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.tune_neighbors or args.tune_fine:
        args.tune = True
    if args.neighbors < 1:
        raise ValueError("--neighbors must be positive")
    if args.iuf_power < 0:
        raise ValueError("--iuf-power must be non-negative")
    if args.tune and args.submit:
        raise ValueError("--tune and --submit cannot be used together")
    train = load_train()
    if args.tune:
        _, iuf_power, neighbors, pop_weight = tune(train, args)
        args.iuf_power = iuf_power
        args.neighbors = neighbors
        args.pop_weight = pop_weight
    else:
        evaluate(train, args)
    if args.submit:
        create_submission(train, args)


if __name__ == "__main__":
    main()
