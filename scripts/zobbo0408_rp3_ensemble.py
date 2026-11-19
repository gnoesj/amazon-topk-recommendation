"""Blend the best Ordering Hybrid with RP3beta."""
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
from zobbo0408_ensemble import build_components, minmax_rows  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_rp3beta import (  # noqa: E402
    apply_beta_and_topk,
    build_transition,
    score_fn,
)


def build_models(train_df, order, args):
    profile, ordering_score_fn = build_components(
        train_df,
        order,
        args.order_alpha,
        args.pop_weight,
        args.window,
        args.decay,
        args.artifact_weight,
        args.previous_share,
    )
    rp_profile, transition, item_degree = build_transition(train_df, args.rp_alpha)
    similarity = apply_beta_and_topk(
        transition,
        item_degree,
        args.rp_beta,
        args.rp_topk,
    )

    def rp3_score_fn(users):
        return minmax_rows(score_fn(rp_profile, similarity)(users).astype(np.float32))

    return profile, ordering_score_fn, rp3_score_fn


def tune(train_df, order, args):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, ordering_score_fn, rp3_score_fn = build_models(train_part, order, args)
    weights = (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
    hits = {weight: 0 for weight in weights}
    started = time.time()

    for start in range(0, len(users), args.eval_batch):
        batch_users = users[start : start + args.eval_batch]
        ordering = ordering_score_fn(batch_users)
        rp3 = rp3_score_fn(batch_users)
        rows = profile[batch_users]
        row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
        for weight in weights:
            scores = ordering + weight * rp3
            scores[row_index, rows.indices] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            for row, user_id in enumerate(batch_users):
                hits[weight] += len(set(top[row].tolist()) & gt[int(user_id)])

    best = (-1.0, 0.0)
    for weight in weights:
        recall = hits[weight] / denominator
        print(f"[validation] rp3_weight={weight:.2f} Recall@20={recall:.5f}")
        if recall > best[0]:
            best = (recall, weight)
    print(
        f"[best] Recall@20={best[0]:.5f} rp3_weight={best[1]:.2f} "
        f"time={time.time() - started:.1f}s"
    )
    return best


def evaluate(train_df, order, args):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, ordering_score_fn, rp3_score_fn = build_models(train_part, order, args)

    def combined(users_batch):
        return ordering_score_fn(users_batch) + args.rp3_weight * rp3_score_fn(users_batch)

    recs = topk_batched(combined, users, profile, batch=args.eval_batch)
    result = recall_at_k(recs, gt)
    print(f"[validation] rp3_weight={args.rp3_weight:.2f} Recall@20={result:.5f}")
    return result


def create_submission(train_df, order, args):
    profile, ordering_score_fn, rp3_score_fn = build_models(train_df, order, args)

    def combined(users_batch):
        return ordering_score_fn(users_batch) + args.rp3_weight * rp3_score_fn(users_batch)

    test_users = load_test_users()
    recs = topk_batched(combined, test_users, profile, batch=args.eval_batch)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_rp3_ensemble",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rp3-weight", type=float, default=0.2)
    parser.add_argument("--rp-alpha", type=float, default=0.4)
    parser.add_argument("--rp-beta", type=float, default=0.25)
    parser.add_argument("--rp-topk", type=int, default=1000)
    parser.add_argument("--order-alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--artifact-weight", type=float, default=0.4)
    parser.add_argument("--previous-share", type=float, default=0.5)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    train_df = load_train()
    order = load_user_order()
    if args.tune:
        _, rp3_weight = tune(train_df, order, args)
        args.rp3_weight = rp3_weight
    else:
        evaluate(train_df, order, args)
    if not args.no_submit:
        create_submission(train_df, order, args)


if __name__ == "__main__":
    main()
