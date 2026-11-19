"""Ordering + LightGCN v1 + TF-IDF + Implicit ALS ensemble."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_als import train_model  # noqa: E402
from zobbo0408_content_tfidf import build_content_model, build_item_features  # noqa: E402
from zobbo0408_ensemble import (  # noqa: E402
    build_components,
    lightgcn_scores,
    load_lightgcn,
    minmax_rows,
)
from zobbo0408_lightgcn import choose_device  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


def build_models(train_df, order, checkpoint_path, item_features, args, device):
    profile, ordering_fn = build_components(
        train_df,
        order,
        args.order_alpha,
        args.pop_weight,
        args.window,
        args.decay,
        args.artifact_weight,
        args.previous_share,
    )
    user_vectors, item_vectors, _ = load_lightgcn(checkpoint_path, train_df, device)
    _, raw_content_fn = build_content_model(train_df, item_features)
    als_model, _ = train_model(
        train_df,
        args.als_factors,
        args.als_regularization,
        args.als_iterations,
        args.als_confidence,
        args.seed,
    )

    def base_fn(users):
        content = minmax_rows(raw_content_fn(users).astype(np.float32))
        light = lightgcn_scores(users, user_vectors, item_vectors)
        return (
            ordering_fn(users)
            + args.lightgcn_weight * light
            + args.content_weight * content
        )

    def als_fn(users):
        scores = als_model.user_factors[users] @ als_model.item_factors.T
        return minmax_rows(scores.astype(np.float32))

    return profile, base_fn, als_fn


def tune(train_df, order, checkpoint_path, item_features, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, base_fn, als_fn = build_models(
        train_part, order, checkpoint_path, item_features, args, device
    )
    weights = (0.0, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4)
    hits = {weight: 0 for weight in weights}
    started = time.time()

    for start in range(0, len(users), args.eval_batch):
        batch_users = users[start : start + args.eval_batch]
        base = base_fn(batch_users)
        als = als_fn(batch_users)
        rows = profile[batch_users]
        row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
        for weight in weights:
            scores = base + weight * als
            scores[row_index, rows.indices] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            for row, user_id in enumerate(batch_users):
                hits[weight] += len(set(top[row].tolist()) & gt[int(user_id)])

    best = (-1.0, 0.0)
    for weight in weights:
        recall = hits[weight] / denominator
        print(f"[validation] als_weight={weight:.2f} Recall@20={recall:.5f}")
        if recall > best[0]:
            best = (recall, weight)
    print(
        f"[best] Recall@20={best[0]:.5f} als_weight={best[1]:.2f} "
        f"time={time.time() - started:.1f}s"
    )
    return best


def evaluate(train_df, order, checkpoint_path, item_features, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, base_fn, als_fn = build_models(
        train_part, order, checkpoint_path, item_features, args, device
    )

    def combined(batch_users):
        return base_fn(batch_users) + args.als_weight * als_fn(batch_users)

    recs = topk_batched(combined, users, profile, batch=args.eval_batch)
    result = recall_at_k(recs, gt)
    print(f"[validation] ALS ensemble Recall@20={result:.5f}")
    return result


def create_submission(train_df, order, checkpoint_path, item_features, args, device):
    profile, base_fn, als_fn = build_models(
        train_df, order, checkpoint_path, item_features, args, device
    )

    def combined(batch_users):
        return base_fn(batch_users) + args.als_weight * als_fn(batch_users)

    test_users = load_test_users()
    recs = topk_batched(combined, test_users, profile, batch=args.eval_batch)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_als_ensemble",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lightgcn-weight", type=float, default=0.35)
    parser.add_argument("--content-weight", type=float, default=0.6)
    parser.add_argument("--als-weight", type=float, default=0.15)
    parser.add_argument("--als-factors", type=int, default=32)
    parser.add_argument("--als-regularization", type=float, default=0.01)
    parser.add_argument("--als-iterations", type=int, default=30)
    parser.add_argument("--als-confidence", type=float, default=20.0)
    parser.add_argument("--max-features", type=int, default=60_000)
    parser.add_argument("--ngram-max", type=int, choices=(1, 2), default=2)
    parser.add_argument("--order-alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--artifact-weight", type=float, default=0.4)
    parser.add_argument("--previous-share", type=float, default=0.5)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.tune and args.submit:
        raise ValueError("--tune and --submit cannot be used together")
    device = choose_device(args.device)
    checkpoint_path = args.checkpoint or find_v1_checkpoint(submit=args.submit)
    train_df = load_train()
    order = load_user_order()
    item_features = build_item_features(args.max_features, args.ngram_max)
    if args.tune:
        _, als_weight = tune(
            train_df, order, checkpoint_path, item_features, args, device
        )
        args.als_weight = als_weight
    elif args.submit:
        if "_full.pt" not in checkpoint_path.name:
            raise ValueError("submission requires a full-data LightGCN v1 checkpoint")
        create_submission(train_df, order, checkpoint_path, item_features, args, device)
    else:
        evaluate(train_df, order, checkpoint_path, item_features, args, device)


if __name__ == "__main__":
    main()
