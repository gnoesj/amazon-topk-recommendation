"""Implicit-feedback ALS recommender using the `implicit` package."""
from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from implicit.als import AlternatingLeastSquares
except ImportError as error:
    raise ImportError(
        "Install the dependency first: python -m pip install implicit"
    ) from error

from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402


def train_model(train_df, factors, regularization, iterations, confidence, seed):
    interaction = to_csr(train_df)
    confidence_matrix = interaction.copy().astype(np.float32)
    confidence_matrix.data *= confidence
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        use_cg=True,
        calculate_training_loss=True,
        random_state=seed,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(confidence_matrix, show_progress=True)
    return model, interaction


def recommend_batched(model, users, interaction, batch_size=1024):
    users = np.asarray(users, dtype=np.int32)
    recommendations = {}
    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        item_ids, _ = model.recommend(
            batch_users,
            interaction[batch_users],
            N=20,
            filter_already_liked_items=True,
            recalculate_user=False,
        )
        recommendations.update(
            (int(user), items.astype(int).tolist())
            for user, items in zip(batch_users, item_ids)
        )
    return recommendations


def evaluate(train_part, validation, args):
    model, interaction = train_model(
        train_part,
        args.factors,
        args.regularization,
        args.iterations,
        args.confidence,
        args.seed,
    )
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = recommend_batched(model, users, interaction, args.eval_batch)
    result = recall_at_k(recs, gt)
    print(
        f"[validation] factors={args.factors} reg={args.regularization} "
        f"iterations={args.iterations} confidence={args.confidence} "
        f"Recall@20={result:.5f}"
    )
    return model, result


def tune(train_part, validation, args):
    factors_values = (32, 64, 128)
    regularization_values = (0.01, 0.05, 0.1)
    confidence_values = (10.0, 20.0, 40.0)
    best = (-1.0, 64, 0.01, 20.0)
    for factors in factors_values:
        for regularization in regularization_values:
            for confidence in confidence_values:
                setting = copy.copy(args)
                setting.factors = factors
                setting.regularization = regularization
                setting.confidence = confidence
                _, score = evaluate(train_part, validation, setting)
                if score > best[0]:
                    best = (score, factors, regularization, confidence)
    print(
        f"[best] Recall@20={best[0]:.5f} factors={best[1]} "
        f"reg={best[2]} confidence={best[3]}"
    )
    return best


def save_model(model, args, score, name):
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    path = output_dir / f"{stamp}_zobbo0408_als_{name}.npz"
    model.save(path)
    print(f"[model] {path} validation={score:.5f}")
    return path


def create_submission(train_df, args, validation_score):
    model, interaction = train_model(
        train_df,
        args.factors,
        args.regularization,
        args.iterations,
        args.confidence,
        args.seed,
    )
    test_users = load_test_users()
    recs = recommend_batched(model, test_users, interaction, args.eval_batch)
    save_model(model, args, validation_score, "full")
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_als",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factors", type=int, default=32)
    parser.add_argument("--regularization", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--confidence", type=float, default=20.0)
    parser.add_argument("--eval-batch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.factors < 1 or args.iterations < 1 or args.confidence <= 0:
        raise ValueError("factors/iterations/confidence must be positive")
    train_df = load_train()
    train_part, validation = split_per_user(train_df, mode=args.split)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    if args.tune:
        score, factors, regularization, confidence = tune(train_part, validation, args)
        args.factors = factors
        args.regularization = regularization
        args.confidence = confidence
        model, _ = evaluate(train_part, validation, args)
    else:
        model, score = evaluate(train_part, validation, args)
    save_model(model, args, score, "validation")
    if not args.no_submit:
        create_submission(train_df, args, score)


if __name__ == "__main__":
    main()
