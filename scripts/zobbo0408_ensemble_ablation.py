"""Leave-one-model-out diagnostics for the current XGBoost ensemble.

The experiment separates two questions:

1. Candidate contribution: how much Recall@K changes when a candidate
   generator is removed from the union.
2. Ranking contribution: keep the full candidate union fixed, remove every
   feature associated with one model, retrain XGBoost, and compare Recall@20.

The fixed candidate pool in step 2 prevents candidate coverage changes from
being confused with ranking-quality changes.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import xgboost as xgb
except ImportError as error:
    raise SystemExit("xgboost is required: python -m pip install xgboost") from error

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from zobbo0408_content_tfidf import build_item_features  # noqa: E402
from zobbo0408_enhanced_reranker import (  # noqa: E402
    add_ease_to_base,
    build_auxiliary_models,
    candidate_batch,
    mask_seen,
)
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_score_reranker import build_base_models, user_context  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402
from zobbo0408_xgb_fullranker import (  # noqa: E402
    full_features,
    make_dataset,
    train_models,
)


MODEL_NAMES = (
    "ordering",
    "lightgcn",
    "content",
    "als",
    "ease",
    "sasrec",
    "review",
    "metadata",
    "userknn",
)
GENERATOR_NAMES = (
    "ordering",
    "lightgcn",
    "content",
    "als",
    "ease",
    "userknn",
)
GENERATOR_SCORE_INDEX = {
    "ordering": 0,
    "lightgcn": 1,
    "content": 2,
    "als": 3,
    "ease": 4,
    "userknn": 8,
}
SOURCE_FEATURE_INDEX = {
    "ordering": 53,
    "lightgcn": 54,
    "content": 55,
    "als": 56,
    "ease": 57,
    "userknn": 58,
}
N_FEATURES = 59


def feature_columns_for_model(model_name: str) -> list[int]:
    """Return raw, interaction, rank, and source columns for one model."""
    model_index = MODEL_NAMES.index(model_name)
    columns = {model_index, 44 + model_index}

    # base/base interactions occupy columns 9..18
    base_pairs = [
        (left, right)
        for left in range(5)
        for right in range(left + 1, 5)
    ]
    for offset, pair in enumerate(base_pairs):
        if model_index in pair:
            columns.add(9 + offset)

    # base/auxiliary interactions occupy columns 19..38
    if model_index < 5:
        for auxiliary_index in range(4):
            columns.add(19 + model_index * 4 + auxiliary_index)
    else:
        auxiliary_index = model_index - 5
        for base_index in range(5):
            columns.add(19 + base_index * 4 + auxiliary_index)

    if model_name in SOURCE_FEATURE_INDEX:
        columns.add(SOURCE_FEATURE_INDEX[model_name])
    return sorted(columns)


def keep_columns(model_name: str | None) -> np.ndarray:
    keep = np.ones(N_FEATURES, dtype=bool)
    if model_name is not None:
        keep[feature_columns_for_model(model_name)] = False
    return np.flatnonzero(keep)


def candidate_sources(base, auxiliary, users, profile, candidate_k):
    """Return per-generator top-K sets for every user in a batch."""
    rows = profile[users]
    all_scores = list(base) + [auxiliary[-1]]
    source_scores = {
        "ordering": all_scores[0],
        "lightgcn": all_scores[1],
        "content": all_scores[2],
        "als": all_scores[3],
        "ease": all_scores[4],
        "userknn": all_scores[5],
    }
    result = {name: [] for name in GENERATOR_NAMES}
    for name, scores in source_scores.items():
        masked = scores.copy()
        mask_seen(masked, rows)
        top = np.argpartition(
            -masked,
            min(candidate_k, masked.shape[1] - 1),
            axis=1,
        )[:, :candidate_k]
        result[name] = [set(row.tolist()) for row in top]
    return result


def initialize_candidate_stats():
    names = ("full",) + tuple(f"without_{name}" for name in GENERATOR_NAMES)
    return {
        name: {"hits": 0, "denominator": 0, "pool": 0, "users": 0}
        for name in names
    }


def update_candidate_stats(stats, source_sets, row, truth):
    denominator = min(len(truth), K)
    full = set().union(*(source_sets[name][row] for name in GENERATOR_NAMES))
    variants = {"full": full}
    for removed in GENERATOR_NAMES:
        variants[f"without_{removed}"] = set().union(
            *(
                source_sets[name][row]
                for name in GENERATOR_NAMES
                if name != removed
            )
        )
    for name, candidate_set in variants.items():
        stats[name]["hits"] += len(candidate_set & truth)
        stats[name]["denominator"] += denominator
        stats[name]["pool"] += len(candidate_set)
        stats[name]["users"] += 1


def candidate_summary(stats, candidate_k):
    summary = {}
    full_recall = stats["full"]["hits"] / max(stats["full"]["denominator"], 1)
    for name, values in stats.items():
        recall = values["hits"] / max(values["denominator"], 1)
        mean_pool = values["pool"] / max(values["users"], 1)
        summary[name] = {
            "recall": recall,
            "delta_vs_full": recall - full_recall,
            "mean_pool": mean_pool,
        }
        print(
            f"[candidate-ablation] setting={name} "
            f"Recall@{candidate_k}={recall:.5f} "
            f"delta={recall - full_recall:+.5f} mean_pool={mean_pool:.1f}"
        )
    return summary


def train_condition(
    condition,
    columns,
    gate_x,
    gate_y,
    gate_row_users,
    gate_users,
    args,
):
    models = []
    fold_users = np.array_split(gate_users, args.folds)
    for fold, validation_users in enumerate(fold_users):
        valid_mask = np.isin(gate_row_users, validation_users)
        train_mask = ~valid_mask
        print(
            f"[ablation-fold] setting={condition} fold={fold + 1}/{args.folds} "
            f"features={len(columns)} train_rows={int(train_mask.sum()):,} "
            f"valid_rows={int(valid_mask.sum()):,}"
        )
        models.extend(
            train_models(
                gate_x[np.ix_(np.flatnonzero(train_mask), columns)],
                gate_y[train_mask],
                gate_x[np.ix_(np.flatnonzero(valid_mask), columns)],
                gate_y[valid_mask],
                args,
                fold,
            )
        )
    return models


def evaluate_all_conditions(
    condition_models,
    condition_columns,
    users,
    gt,
    profile,
    base_fn,
    auxiliary_fn,
    contexts,
    args,
):
    hits = {condition: 0 for condition in condition_models}
    denominator = 0
    candidate_stats = initialize_candidate_stats()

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
        sources = candidate_sources(
            base,
            auxiliary,
            batch_users,
            profile,
            args.candidate_k,
        )

        feature_parts = []
        candidate_parts = []
        lengths = []
        truths = []
        for row, user in enumerate(batch_users):
            candidate = np.fromiter(candidates[row], dtype=np.int32)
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
            candidate_parts.append(candidate)
            lengths.append(len(candidate))
            truth = set(gt[int(user)])
            truths.append(truth)
            denominator += min(len(truth), K)
            update_candidate_stats(candidate_stats, sources, row, truth)

        batch_features = np.concatenate(feature_parts)
        offsets = np.cumsum([0] + lengths)
        for condition, models in condition_models.items():
            columns = condition_columns[condition]
            matrix = xgb.DMatrix(batch_features[:, columns])
            predictions = np.mean(
                [
                    model.predict(
                        matrix,
                        iteration_range=(0, model.best_iteration + 1),
                    )
                    for _, _, model in models
                ],
                axis=0,
            )
            for row, candidate in enumerate(candidate_parts):
                values = predictions[offsets[row] : offsets[row + 1]]
                top = candidate[np.argsort(-values)[:K]]
                hits[condition] += len(set(top.tolist()) & truths[row])

        completed = min(start + args.batch_users, len(users))
        if completed % 1600 < args.batch_users:
            print(f"[ablation-predict] users={completed:,}/{len(users):,}")

    ranking = {
        condition: value / max(denominator, 1)
        for condition, value in hits.items()
    }
    full_score = ranking["full"]
    for condition, score in ranking.items():
        print(
            f"[ranking-ablation] setting={condition} Recall@20={score:.5f} "
            f"delta={score - full_score:+.5f}"
        )
    return ranking, candidate_summary(candidate_stats, args.candidate_k)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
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
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    if args.ease_mode != "candidate" or args.userknn_mode != "candidate":
        raise ValueError(
            "Ablation requires --ease-mode candidate and "
            "--userknn-mode candidate for the current full pipeline"
        )
    started = time.time()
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
    auxiliary_fn = build_auxiliary_models(train_part, profile, args, device)
    contexts = user_context(train_part)

    users = np.array(sorted(gt), dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    outer_cut = len(users) // 2
    gate_users, eval_users = users[:outer_cut], users[outer_cut:]

    gate_x, gate_y, gate_row_users = make_dataset(
        gate_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
        "ablation-gate",
    )

    condition_columns = {"full": keep_columns(None)}
    for model_name in args.models:
        condition_columns[f"without_{model_name}"] = keep_columns(model_name)
        print(
            f"[feature-ablation] model={model_name} "
            f"removed={feature_columns_for_model(model_name)} "
            f"remaining={len(condition_columns[f'without_{model_name}'])}"
        )

    condition_models = {}
    for condition, columns in condition_columns.items():
        condition_started = time.time()
        print(f"[ablation-train] setting={condition} features={len(columns)}")
        condition_models[condition] = train_condition(
            condition,
            columns,
            gate_x,
            gate_y,
            gate_row_users,
            gate_users,
            args,
        )
        print(
            f"[ablation-time] setting={condition} "
            f"seconds={time.time() - condition_started:.1f}"
        )
        gc.collect()

    del gate_x, gate_y, gate_row_users
    gc.collect()

    ranking, candidate = evaluate_all_conditions(
        condition_models,
        condition_columns,
        eval_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
    )

    result = {
        "config": {
            "models": args.models,
            "folds": args.folds,
            "seeds": args.seeds,
            "candidate_k": args.candidate_k,
            "split": args.split,
        },
        "ranking_ablation": ranking,
        "candidate_ablation": candidate,
        "elapsed_seconds": time.time() - started,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = args.output or (
        OUTPUT_DIR
        / f"{datetime.now().strftime('%m%d_%H%M%S')}_zobbo0408_ensemble_ablation.json"
    )
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[summary] {output}")
    print(f"[total-time] seconds={time.time() - started:.1f}")


if __name__ == "__main__":
    main()
