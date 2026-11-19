"""Scalable low-rank EASE recommender for the Amazon Top-20 competition.

Exact EASE requires inverting a dense 19,547 x 19,547 matrix.  This version
uses a truncated SVD representation of X^T X and the Woodbury identity.  It
preserves the ridge-regression idea while reducing memory and compute.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


@dataclass
class Config:
    rank: int = 512
    regularization: float = 500.0
    n_iter: int = 7
    eval_batch: int = 256
    seed: int = SEED
    split: str = "random"


def fit_basis(interaction, config: Config):
    """Fit V and singular values once; lambda can then be tuned cheaply."""
    started = time.time()
    svd = TruncatedSVD(
        n_components=config.rank,
        n_iter=config.n_iter,
        random_state=config.seed,
        algorithm="randomized",
    )
    svd.fit(interaction)
    components = svd.components_.T.astype(np.float32, copy=False)
    singular_values = svd.singular_values_.astype(np.float32, copy=False)
    print(
        f"[svd] rank={config.rank} n_iter={config.n_iter} "
        f"explained={svd.explained_variance_ratio_.sum():.5f} "
        f"time={time.time()-started:.1f}s"
    )
    return components, singular_values


def build_factors(components, singular_values, regularization):
    """Construct the low-rank precision factors from Woodbury identity."""
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    squared = singular_values.astype(np.float64) ** 2
    coefficient = squared / (
        regularization * (squared + regularization)
    )
    factors = components * np.sqrt(coefficient).astype(np.float32)[None, :]
    diagonal_precision = (
        1.0 / regularization
        - np.square(factors, dtype=np.float64).sum(axis=1)
    ).astype(np.float32)
    # Numerical safety for very small approximate diagonal values.
    diagonal_precision = np.maximum(diagonal_precision, 1e-8)
    if not np.isfinite(factors).all() or not np.isfinite(
        diagonal_precision
    ).all():
        raise FloatingPointError("Low-rank EASE produced non-finite factors")
    return factors.astype(np.float32), diagonal_precision


def make_score_fn(interaction, factors, diagonal_precision):
    def score(users):
        user_latent = interaction[users] @ factors
        scores = user_latent @ factors.T
        scores /= diagonal_precision[None, :]
        return scores.astype(np.float32, copy=False)

    return score


def evaluate(
    interaction,
    validation,
    factors,
    diagonal_precision,
    eval_batch,
):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recommendations = topk_batched(
        make_score_fn(interaction, factors, diagonal_precision),
        users,
        interaction,
        batch=eval_batch,
    )
    return recall_at_k(recommendations, gt)


def tune(
    interaction,
    validation,
    components,
    singular_values,
    config,
    values=None,
):
    if values is None:
        values = (10.0, 30.0, 100.0, 300.0, 500.0, 1000.0, 3000.0)
    best = (-1.0, config.regularization, None, None)
    for regularization in values:
        started = time.time()
        factors, diagonal = build_factors(
            components, singular_values, regularization
        )
        result = evaluate(
            interaction,
            validation,
            factors,
            diagonal,
            config.eval_batch,
        )
        print(
            f"[validation] rank={config.rank} "
            f"regularization={regularization:.0f} "
            f"Recall@20={result:.5f} time={time.time()-started:.1f}s"
        )
        if result > best[0]:
            best = (result, regularization, factors, diagonal)
    print(
        f"[best] Recall@20={best[0]:.5f} rank={config.rank} "
        f"regularization={best[1]:.0f}"
    )
    return best


def save_model(components, singular_values, factors, diagonal, config, score):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / (
        f"{datetime.now():%m%d_%H%M%S}_zobbo0408_ease_validation.npz"
    )
    np.savez_compressed(
        path,
        components=components,
        singular_values=singular_values,
        factors=factors,
        diagonal_precision=diagonal,
        config=json.dumps(asdict(config)),
        validation=np.float32(score),
    )
    print(f"[model] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--regularization", type=float, default=500.0)
    parser.add_argument("--n-iter", type=int, default=7)
    parser.add_argument("--eval-batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument(
        "--regularizations",
        type=float,
        nargs="+",
        help="Custom regularization grid; implies --tune",
    )
    parser.add_argument(
        "--load-basis",
        type=Path,
        help="Reuse components/singular_values from an existing EASE .npz",
    )
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if (args.tune or args.regularizations) and args.submit:
        raise ValueError("--tune and --submit cannot be used together")
    if args.load_basis and args.submit:
        raise ValueError(
            "validation basis cannot create a full-data submission"
        )
    config = Config(
        rank=args.rank,
        regularization=args.regularization,
        n_iter=args.n_iter,
        eval_batch=args.eval_batch,
        seed=args.seed,
        split=args.split,
    )
    train = load_train()
    train_part, validation = split_per_user(train, mode=config.split)
    print(
        f"[split] mode={config.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    interaction = to_csr(train_part)
    if args.load_basis:
        loaded = np.load(args.load_basis, allow_pickle=False)
        components = loaded["components"].astype(np.float32, copy=False)
        singular_values = loaded["singular_values"].astype(
            np.float32, copy=False
        )
        config.rank = components.shape[1]
        print(
            f"[basis] loaded={args.load_basis} rank={config.rank} "
            f"items={components.shape[0]:,}"
        )
    else:
        components, singular_values = fit_basis(interaction, config)

    if args.tune or args.regularizations:
        score, regularization, factors, diagonal = tune(
            interaction,
            validation,
            components,
            singular_values,
            config,
            values=args.regularizations,
        )
        config.regularization = regularization
    else:
        factors, diagonal = build_factors(
            components, singular_values, config.regularization
        )
        score = evaluate(
            interaction,
            validation,
            factors,
            diagonal,
            config.eval_batch,
        )
        print(
            f"[validation] LowRank-EASE Recall@20={score:.5f} "
            f"rank={config.rank} regularization={config.regularization:.0f}"
        )
    save_model(
        components,
        singular_values,
        factors,
        diagonal,
        config,
        score,
    )

    if args.submit:
        # Refit the basis on every interaction before creating recommendations.
        full_interaction = to_csr(train)
        full_components, full_singular = fit_basis(full_interaction, config)
        full_factors, full_diagonal = build_factors(
            full_components, full_singular, config.regularization
        )
        users = load_test_users()
        recommendations = topk_batched(
            make_score_fn(full_interaction, full_factors, full_diagonal),
            users,
            full_interaction,
            batch=config.eval_batch,
        )
        path = save_submission(
            recommendations,
            users,
            "zobbo0408_ease",
            seen=user_item_sets(train),
        )
        print(f"[submission] {path}")


if __name__ == "__main__":
    main()
