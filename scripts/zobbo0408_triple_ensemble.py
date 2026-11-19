"""Three-model ensemble: Ordering Hybrid + LightGCN v1 + RP3beta."""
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
from zobbo0408_ensemble import (  # noqa: E402
    build_components,
    lightgcn_scores,
    load_lightgcn,
    minmax_rows,
)
from zobbo0408_lightgcn import choose_device  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_rp3beta import apply_beta_and_topk, build_transition, score_fn  # noqa: E402


def find_v1_checkpoint(submit: bool) -> Path:
    """Select LightGCN v1 only; v2 has lower validation performance."""
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    suffix = "full.pt" if submit else "validation.pt"
    candidates = list(output_dir.glob(f"*_zobbo0408_lightgcn_{suffix}"))
    if not candidates:
        raise FileNotFoundError(f"LightGCN v1 {suffix} checkpoint not found in {output_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def build_all_models(train_df, order, checkpoint_path, args, device):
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
    user_vectors, item_vectors, _ = load_lightgcn(checkpoint_path, train_df, device)
    rp_profile, transition, item_degree = build_transition(train_df, args.rp_alpha)
    rp_similarity = apply_beta_and_topk(
        transition,
        item_degree,
        args.rp_beta,
        args.rp_topk,
    )

    def rp3_score_fn(users):
        scores = score_fn(rp_profile, rp_similarity)(users).astype(np.float32)
        return minmax_rows(scores)

    def light_score_fn(users):
        return lightgcn_scores(users, user_vectors, item_vectors)

    return profile, ordering_score_fn, light_score_fn, rp3_score_fn


def tune(train_df, order, checkpoint_path, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, ordering_fn, light_fn, rp3_fn = build_all_models(
        train_part, order, checkpoint_path, args, device
    )
    light_weights = (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    rp3_weights = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
    combinations = [(lw, rw) for lw in light_weights for rw in rp3_weights]
    hits = {pair: 0 for pair in combinations}
    started = time.time()

    for start in range(0, len(users), args.eval_batch):
        batch_users = users[start : start + args.eval_batch]
        ordering = ordering_fn(batch_users)
        light = light_fn(batch_users)
        rp3 = rp3_fn(batch_users)
        rows = profile[batch_users]
        row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
        for light_weight, rp3_weight in combinations:
            scores = ordering + light_weight * light + rp3_weight * rp3
            scores[row_index, rows.indices] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            for row, user_id in enumerate(batch_users):
                hits[(light_weight, rp3_weight)] += len(
                    set(top[row].tolist()) & gt[int(user_id)]
                )

    best = (-1.0, 0.0, 0.0)
    for light_weight, rp3_weight in combinations:
        recall = hits[(light_weight, rp3_weight)] / denominator
        print(
            f"[validation] lightgcn_weight={light_weight:.2f} "
            f"rp3_weight={rp3_weight:.2f} Recall@20={recall:.5f}"
        )
        if recall > best[0]:
            best = (recall, light_weight, rp3_weight)
    print(
        f"[best] Recall@20={best[0]:.5f} lightgcn_weight={best[1]:.2f} "
        f"rp3_weight={best[2]:.2f} time={time.time() - started:.1f}s"
    )
    return best


def evaluate(train_df, order, checkpoint_path, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, ordering_fn, light_fn, rp3_fn = build_all_models(
        train_part, order, checkpoint_path, args, device
    )

    def combined(batch_users):
        return (
            ordering_fn(batch_users)
            + args.lightgcn_weight * light_fn(batch_users)
            + args.rp3_weight * rp3_fn(batch_users)
        )

    recs = topk_batched(combined, users, profile, batch=args.eval_batch)
    result = recall_at_k(recs, gt)
    print(
        f"[validation] lightgcn_weight={args.lightgcn_weight:.2f} "
        f"rp3_weight={args.rp3_weight:.2f} Recall@20={result:.5f}"
    )
    return result


def create_submission(train_df, order, checkpoint_path, args, device):
    profile, ordering_fn, light_fn, rp3_fn = build_all_models(
        train_df, order, checkpoint_path, args, device
    )

    def combined(batch_users):
        return (
            ordering_fn(batch_users)
            + args.lightgcn_weight * light_fn(batch_users)
            + args.rp3_weight * rp3_fn(batch_users)
        )

    test_users = load_test_users()
    recs = topk_batched(combined, test_users, profile, batch=args.eval_batch)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_triple_ensemble",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lightgcn-weight", type=float, default=0.3)
    parser.add_argument("--rp3-weight", type=float, default=0.15)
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
    if args.tune:
        _, light_weight, rp3_weight = tune(
            train_df, order, checkpoint_path, args, device
        )
        args.lightgcn_weight = light_weight
        args.rp3_weight = rp3_weight
    elif args.submit:
        if "_full.pt" not in checkpoint_path.name:
            raise ValueError("submission requires a full-data LightGCN v1 checkpoint")
        create_submission(train_df, order, checkpoint_path, args, device)
    else:
        evaluate(train_df, order, checkpoint_path, args, device)


if __name__ == "__main__":
    main()
