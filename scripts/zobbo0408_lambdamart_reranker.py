"""LambdaMART reranker over the enhanced ensemble's candidate features."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import lightgbm as lgb
except ImportError as error:
    raise SystemExit(
        "lightgbm is required: python -m pip install lightgbm"
    ) from error

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from zobbo0408_content_tfidf import build_item_features  # noqa: E402
from zobbo0408_enhanced_reranker import (  # noqa: E402
    add_ease_to_base,
    build_auxiliary_models,
    candidate_batch,
    enhanced_features,
)
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_score_reranker import (  # noqa: E402
    build_base_models,
    user_context,
)
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


def make_rank_data(
    users, gt, profile, base_fn, auxiliary_fn, contexts, args, seed_offset=0
):
    """Create one LambdaRank query group per user with sampled negatives."""
    rng = np.random.default_rng(args.seed + seed_offset)
    feature_parts, label_parts, groups = [], [], []
    coverage_hits = coverage_total = 0
    for start in range(0, len(users), args.batch_users):
        batch_users = users[start : start + args.batch_users]
        base, auxiliary, candidates = candidate_batch(
            batch_users,
            profile,
            base_fn,
            auxiliary_fn,
            args.candidate_k,
            args.ease_mode,
            args.userknn_mode,
        )
        for row, user in enumerate(batch_users):
            candidate = np.fromiter(candidates[row], dtype=np.int32)
            truth = set(gt[int(user)])
            positive = np.array(
                [item for item in candidate if int(item) in truth],
                dtype=np.int32,
            )
            negative = np.array(
                [item for item in candidate if int(item) not in truth],
                dtype=np.int32,
            )
            coverage_hits += len(positive)
            coverage_total += min(len(truth), K)
            if not len(positive) or not len(negative):
                continue
            negative_count = min(
                len(negative), args.negatives * len(positive)
            )
            sampled_negative = rng.choice(
                negative, negative_count, replace=False
            )
            items = np.concatenate((positive, sampled_negative))
            labels = np.concatenate(
                (
                    np.ones(len(positive), dtype=np.int8),
                    np.zeros(len(sampled_negative), dtype=np.int8),
                )
            )
            permutation = rng.permutation(len(items))
            items, labels = items[permutation], labels[permutation]
            base_values = np.column_stack(
                [scores[row, items] for scores in base]
            )
            auxiliary_values = np.column_stack(
                [scores[row, items] for scores in auxiliary]
            )
            feature_parts.append(
                enhanced_features(
                    base_values,
                    auxiliary_values,
                    contexts[int(user)],
                )
            )
            label_parts.append(labels)
            groups.append(len(items))
        completed = min(start + args.batch_users, len(users))
        if completed % 1600 < args.batch_users:
            print(f"[rank-cache] users={completed:,}/{len(users):,}")
    features = np.concatenate(feature_parts).astype(np.float32, copy=False)
    labels = np.concatenate(label_parts)
    groups = np.asarray(groups, dtype=np.int32)
    print(
        f"[rank-cache] rows={len(labels):,} groups={len(groups):,} "
        f"candidate_recall={coverage_hits / max(coverage_total, 1):.5f}"
    )
    return features, labels, groups


def recommend(
    ranker, users, gt, profile, base_fn, auxiliary_fn, contexts, args
):
    recommendations = {}
    coverage_hits = coverage_total = 0
    for start in range(0, len(users), args.batch_users):
        batch_users = users[start : start + args.batch_users]
        base, auxiliary, candidates = candidate_batch(
            batch_users,
            profile,
            base_fn,
            auxiliary_fn,
            args.candidate_k,
            args.ease_mode,
            args.userknn_mode,
        )
        for row, user in enumerate(batch_users):
            candidate = np.fromiter(candidates[row], dtype=np.int32)
            base_values = np.column_stack(
                [scores[row, candidate] for scores in base]
            )
            auxiliary_values = np.column_stack(
                [scores[row, candidate] for scores in auxiliary]
            )
            features = enhanced_features(
                base_values, auxiliary_values, contexts[int(user)]
            )
            values = ranker.predict(
                features, num_iteration=ranker.best_iteration_
            )
            recommendations[int(user)] = candidate[
                np.argsort(-values)[:K]
            ].tolist()
            truth = set(gt[int(user)])
            coverage_hits += len(set(candidate.tolist()) & truth)
            coverage_total += min(len(truth), K)
    print(
        f"[candidate] Recall@{args.candidate_k}="
        f"{coverage_hits / max(coverage_total, 1):.5f}"
    )
    return recommendations


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ease-checkpoint", type=Path)
    parser.add_argument(
        "--ease-mode", choices=("feature", "candidate"), default="feature"
    )
    parser.add_argument(
        "--userknn-mode", choices=("feature", "candidate"), default="candidate"
    )
    parser.add_argument("--userknn-neighbors", type=int, default=750)
    parser.add_argument("--userknn-iuf-power", type=float, default=0.40)
    parser.add_argument("--userknn-jobs", type=int, default=-1)
    parser.add_argument("--candidate-k", type=int, default=200)
    parser.add_argument("--negatives", type=int, default=30)
    parser.add_argument("--trees", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=40)
    parser.add_argument("--early-stopping", type=int, default=50)
    parser.add_argument("--batch-users", type=int, default=128)
    parser.add_argument("--review-features", type=int, default=30_000)
    parser.add_argument("--als-factors", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    train = load_train()
    train_part, validation = split_per_user(train, mode=args.split)
    gt = gt_from_df(validation)
    order = load_user_order()
    item_features = build_item_features(60_000, 2)
    checkpoint = args.checkpoint or find_v1_checkpoint(submit=False)
    profile, raw_base_fn = build_base_models(
        train_part, order, checkpoint, item_features, args, device
    )
    base_fn = add_ease_to_base(train_part, raw_base_fn, args)
    auxiliary_fn = build_auxiliary_models(
        train_part, profile, args, device
    )
    contexts = user_context(train_part)

    users = np.array(sorted(gt), dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    outer_cut = len(users) // 2
    gate_users, eval_users = users[:outer_cut], users[outer_cut:]
    inner_cut = int(len(gate_users) * 0.8)
    rank_train_users = gate_users[:inner_cut]
    rank_valid_users = gate_users[inner_cut:]

    train_x, train_y, train_group = make_rank_data(
        rank_train_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
        seed_offset=0,
    )
    valid_x, valid_y, valid_group = make_rank_data(
        rank_valid_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
        seed_offset=1,
    )
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=args.trees,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=args.seed,
        n_jobs=-1,
        verbosity=-1,
    )
    ranker.fit(
        train_x,
        train_y,
        group=train_group,
        eval_set=[(valid_x, valid_y)],
        eval_group=[valid_group],
        eval_at=[20],
        callbacks=[
            lgb.early_stopping(args.early_stopping),
            lgb.log_evaluation(25),
        ],
    )
    print(f"[lambdamart] best_iteration={ranker.best_iteration_}")
    recommendations = recommend(
        ranker,
        eval_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
    )
    eval_gt = {int(user): gt[int(user)] for user in eval_users}
    result = recall_at_k(recommendations, eval_gt)
    print(
        f"[validation] LambdaMART Recall@20={result:.5f} "
        f"users={len(eval_users):,}"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "zobbo0408_lambdamart_validation.txt"
    ranker.booster_.save_model(model_path)
    print(f"[model] {model_path}")


if __name__ == "__main__":
    main()
