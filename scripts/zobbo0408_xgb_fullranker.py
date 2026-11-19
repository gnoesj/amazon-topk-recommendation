"""Full-candidate XGBoost ranker developed from the team's branch evidence.

Unlike the sampled-pair neural reranker, this model labels every candidate and
learns binary relevance. Per-user ranks and source flags make score scales
comparable and explain which generator proposed each item.

Branch provenance (inspected from the shared team repository):
* origin/sean237333 and origin/main@bf8edd7:
  random-vs-temporal split diagnosis; random 10% validation is retained.
* origin/gnoesj@d8762ec:
  full-candidate binary GBDT ranking, EASE/RP3/BPR candidate diversity,
  per-user rank/normalization/source features, three-fold sufficiency, and the
  finding that five folds did not improve local or leaderboard performance.
* origin/kwonyeonghun@c9beb2e:
  V7's multi-source 98-feature pipeline and multi-seed XGBoost/CatBoost/MLP
  prediction averaging. This script adopts the explainable XGBoost multi-seed
  principle, but does not claim to reproduce the complete V7 pipeline.
* origin/zobbo0408 plus local uncommitted experiments:
  Ordering Hybrid, LightGCN, Content-TFIDF, ALS, EASE, UserKNN, SASRec,
  Review-TFIDF, Metadata Tower, and the 44-feature enhanced reranker base.
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import xgboost as xgb
except ImportError as error:
    raise SystemExit("xgboost is required: python -m pip install xgboost") from error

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
from zobbo0408_score_reranker import build_base_models, user_context  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


PROVENANCE = (
    "origin/sean237333 + origin/main@bf8edd7: random split diagnosis",
    "origin/gnoesj@d8762ec: full-candidate GBDT, rank/source features, "
    "EASE candidates, 3-fold sufficiency",
    "origin/kwonyeonghun@c9beb2e: V7 multi-seed heterogeneous ranker ensemble",
    "origin/zobbo0408 + local work: 44-feature enhanced ensemble base",
)


def full_features(base_values, auxiliary_values, context, candidate_k):
    """44 existing features + 9 within-user ranks + 6 source indicators."""
    core = enhanced_features(base_values, auxiliary_values, context)
    scores = np.column_stack((base_values, auxiliary_values))
    order = np.argsort(-scores, axis=0, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    for column in range(scores.shape[1]):
        ranks[order[:, column], column] = np.arange(
            1, len(scores) + 1, dtype=np.float32
        )
    normalized_ranks = ranks / max(len(scores), 1)
    # Candidate generators are base 0..4 (including EASE) and UserKNN.
    source_columns = (0, 1, 2, 3, 4, 8)
    source_flags = np.column_stack(
        [ranks[:, column] <= candidate_k for column in source_columns]
    ).astype(np.float32)
    return np.column_stack((core, normalized_ranks, source_flags)).astype(
        np.float32, copy=False
    )


def make_dataset(
    users, gt, profile, base_fn, auxiliary_fn, contexts, args, label_name
):
    feature_parts, label_parts, user_parts = [], [], []
    used_users = coverage_hits = coverage_total = 0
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
            labels = np.fromiter(
                (int(int(item) in truth) for item in candidate),
                dtype=np.int8,
                count=len(candidate),
            )
            coverage_hits += int(labels.sum())
            coverage_total += min(len(truth), K)
            # With no positive candidate the query cannot teach relative order.
            if not labels.any():
                continue
            base_values = np.column_stack(
                [scores[row, candidate] for scores in base]
            )
            auxiliary_values = np.column_stack(
                [scores[row, candidate] for scores in auxiliary]
            )
            feature_parts.append(
                full_features(
                    base_values,
                    auxiliary_values,
                    contexts[int(user)],
                    args.candidate_k,
                )
            )
            label_parts.append(labels)
            user_parts.append(
                np.full(len(candidate), int(user), dtype=np.int32)
            )
            used_users += 1
        completed = min(start + args.batch_users, len(users))
        if completed % 1600 < args.batch_users:
            print(f"[{label_name}-cache] users={completed:,}/{len(users):,}")
    features = np.concatenate(feature_parts).astype(np.float32, copy=False)
    labels = np.concatenate(label_parts)
    row_users = np.concatenate(user_parts)
    print(
        f"[{label_name}-cache] rows={len(labels):,} features={features.shape[1]} "
        f"positive={int(labels.sum()):,} users={used_users:,} "
        f"candidate_recall={coverage_hits / max(coverage_total, 1):.5f}"
    )
    return features, labels, row_users


def train_models(train_x, train_y, valid_x, valid_y, args, fold):
    train_matrix = xgb.QuantileDMatrix(
        train_x, label=train_y, max_bin=args.max_bin
    )
    valid_matrix = xgb.QuantileDMatrix(
        valid_x, label=valid_y, ref=train_matrix, max_bin=args.max_bin
    )
    models = []
    for seed in args.seeds:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "eta": args.learning_rate,
            "tree_method": "hist",
            "device": args.xgb_device,
            "grow_policy": "lossguide",
            "max_leaves": args.max_leaves,
            "max_depth": 0,
            "min_child_weight": args.min_child_weight,
            "subsample": 0.8,
            "colsample_bytree": 0.9,
            "lambda": 10.0,
            "max_bin": args.max_bin,
            "seed": seed,
        }
        model = xgb.train(
            params,
            train_matrix,
            num_boost_round=args.rounds,
            evals=[(valid_matrix, "validation")],
            early_stopping_rounds=args.early_stopping,
            verbose_eval=50,
        )
        print(
            f"[xgb] fold={fold} seed={seed} "
            f"best_iteration={model.best_iteration} "
            f"best_score={model.best_score}"
        )
        models.append((fold, seed, model))
    return models


def recommend(
    models, users, gt, profile, base_fn, auxiliary_fn, contexts, args
):
    recommendations = {}
    coverage_hits = coverage_total = 0
    model_hits = {(fold, seed): 0 for fold, seed, _ in models}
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
            features = full_features(
                base_values,
                auxiliary_values,
                contexts[int(user)],
                args.candidate_k,
            )
            matrix = xgb.DMatrix(features)
            model_values = [
                model.predict(
                    matrix,
                    iteration_range=(0, model.best_iteration + 1),
                )
                for _, _, model in models
            ]
            values = np.mean(model_values, axis=0)
            recommendations[int(user)] = candidate[
                np.argsort(-values)[:K]
            ].tolist()
            truth = set(gt[int(user)])
            for (fold, seed, _), single_values in zip(models, model_values):
                single_top = candidate[np.argsort(-single_values)[:K]]
                model_hits[(fold, seed)] += len(
                    set(single_top.tolist()) & truth
                )
            coverage_hits += len(set(candidate.tolist()) & truth)
            coverage_total += min(len(truth), K)
        completed = min(start + args.batch_users, len(users))
        if completed % 1600 < args.batch_users:
            print(f"[predict] users={completed:,}/{len(users):,}")
    print(
        f"[candidate] Recall@{args.candidate_k}="
        f"{coverage_hits / max(coverage_total, 1):.5f}"
    )
    for (fold, seed), hits in model_hits.items():
        print(
            f"[individual] fold={fold} seed={seed} "
            f"Recall@20={hits / max(coverage_total, 1):.5f}"
        )
    return recommendations


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ease-checkpoint", type=Path)
    parser.add_argument(
        "--ease-mode", choices=("feature", "candidate"), default="candidate"
    )
    parser.add_argument(
        "--userknn-mode", choices=("feature", "candidate"), default="candidate"
    )
    parser.add_argument("--userknn-neighbors", type=int, default=750)
    parser.add_argument("--userknn-iuf-power", type=float, default=0.40)
    parser.add_argument("--userknn-jobs", type=int, default=-1)
    parser.add_argument("--candidate-k", type=int, default=200)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 43, 44]
    )
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1800)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-leaves", type=int, default=31)
    parser.add_argument("--min-child-weight", type=float, default=0.5)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--batch-users", type=int, default=128)
    parser.add_argument("--review-features", type=int, default=30_000)
    parser.add_argument("--als-factors", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--xgb-device", default="cuda")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    for source in PROVENANCE:
        print(f"[provenance] {source}")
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
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    gate_x, gate_y, gate_row_users = make_dataset(
        gate_users, gt, profile, base_fn, auxiliary_fn,
        contexts, args, "gate",
    )
    fold_users = np.array_split(gate_users, args.folds)
    models = []
    for fold, validation_users in enumerate(fold_users):
        valid_mask = np.isin(gate_row_users, validation_users)
        train_mask = ~valid_mask
        print(
            f"[fold] {fold + 1}/{args.folds} "
            f"train_rows={int(train_mask.sum()):,} "
            f"valid_rows={int(valid_mask.sum()):,}"
        )
        models.extend(
            train_models(
                gate_x[train_mask], gate_y[train_mask],
                gate_x[valid_mask], gate_y[valid_mask],
                args, fold,
            )
        )
    del gate_x, gate_y, gate_row_users
    gc.collect()

    recommendations = recommend(
        models, eval_users, gt, profile, base_fn, auxiliary_fn,
        contexts, args,
    )
    eval_gt = {int(user): gt[int(user)] for user in eval_users}
    result = recall_at_k(recommendations, eval_gt)
    print(
        f"[validation] XGB-FullRanker Recall@20={result:.5f} "
        f"users={len(eval_users):,} folds={args.folds} "
        f"seeds={args.seeds} models={len(models)}"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for fold, seed, model in models:
        path = OUTPUT_DIR / (
            f"zobbo0408_xgb_fullranker_f{fold}_s{seed}.json"
        )
        model.save_model(path)
        print(f"[model] {path}")


if __name__ == "__main__":
    main()
