"""Blend the best ordering hybrid with a trained LightGCN checkpoint.

Tune on the common validation split:
    python -u scripts/zobbo0408_ensemble.py --tune --no-submit

Create a submission with a full-data LightGCN checkpoint:
    python -u scripts/zobbo0408_ensemble.py \
        --checkpoint outputs/..._zobbo0408_lightgcn_full.pt \
        --lightgcn-weight 0.1 --submit
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_hybrid import build_similarity, popularity_prior  # noqa: E402
from zobbo0408_lightgcn import LightGCN, build_normalized_graph, choose_device  # noqa: E402
from zobbo0408_ordering_hybrid import (  # noqa: E402
    build_order_neighbors,
    load_user_order,
    normalize_rows,
)


def minmax_rows(scores: np.ndarray) -> np.ndarray:
    """Scale each user's scores to [0, 1] without changing its ranking."""
    minimum = scores.min(axis=1, keepdims=True)
    maximum = scores.max(axis=1, keepdims=True)
    return (scores - minimum) / np.maximum(maximum - minimum, 1e-8)


def find_checkpoint(submit: bool) -> Path:
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    suffix = "full.pt" if submit else "validation.pt"
    candidates = list(output_dir.glob(f"*_zobbo0408_lightgcn*_{suffix}"))
    if not candidates:
        raise FileNotFoundError(f"LightGCN {suffix} checkpoint was not found in {output_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_lightgcn(checkpoint_path: Path, graph_df, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    model = LightGCN(int(config["dim"]), int(config["layers"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    graph = build_normalized_graph(graph_df, device)
    model.eval()
    with torch.no_grad():
        user_vectors, item_vectors = model.propagate(graph)
    print(
        f"[lightgcn] checkpoint={checkpoint_path} epoch={checkpoint.get('epoch')} "
        f"validation={checkpoint.get('recall_at_20')}"
    )
    return user_vectors, item_vectors, config


def build_components(
    train_df,
    order,
    alpha,
    pop_weight,
    window,
    decay,
    artifact_weight,
    previous_share,
):
    profile, similarity = build_similarity(train_df, alpha)
    neighbors = build_order_neighbors(order, window, decay, previous_share)
    pop = popularity_prior(train_df)

    def ordering_scores(users):
        itemknn = normalize_rows(
            (profile[users] @ similarity).toarray().astype(np.float32)
        )
        artifact = normalize_rows(
            (neighbors[users] @ profile).toarray().astype(np.float32)
        )
        combined = itemknn + pop_weight * pop[None, :] + artifact_weight * artifact
        return minmax_rows(combined)

    return profile, ordering_scores


def lightgcn_scores(users, user_vectors, item_vectors):
    user_ids = torch.as_tensor(users, dtype=torch.long, device=user_vectors.device)
    with torch.no_grad():
        scores = user_vectors[user_ids] @ item_vectors.T
    return minmax_rows(scores.float().cpu().numpy())


def tune(
    train_df,
    order,
    checkpoint_path,
    args,
    device,
):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, ordering_score_fn = build_components(
        train_part,
        order,
        args.alpha,
        args.pop_weight,
        args.window,
        args.decay,
        args.artifact_weight,
        args.previous_share,
    )
    user_vectors, item_vectors, checkpoint_config = load_lightgcn(
        checkpoint_path, train_part, device
    )
    if checkpoint_config.get("split", args.split) != args.split:
        raise ValueError("checkpoint split and requested split are different")

    weights = (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
    hits = {weight: 0 for weight in weights}
    started = time.time()
    for start in range(0, len(users), args.eval_batch):
        batch_users = users[start : start + args.eval_batch]
        ordering = ordering_score_fn(batch_users)
        lightgcn = lightgcn_scores(batch_users, user_vectors, item_vectors)
        rows = profile[batch_users]
        row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
        for weight in weights:
            scores = ordering + weight * lightgcn
            scores[row_index, rows.indices] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            for row, user_id in enumerate(batch_users):
                hits[weight] += len(set(top[row].tolist()) & gt[int(user_id)])

    best = (-1.0, 0.0)
    for weight in weights:
        recall = hits[weight] / denominator
        print(f"[validation] lightgcn_weight={weight:.2f} Recall@20={recall:.5f}")
        if recall > best[0]:
            best = (recall, weight)
    print(
        f"[best] Recall@20={best[0]:.5f} lightgcn_weight={best[1]:.2f} "
        f"time={time.time() - started:.1f}s"
    )
    return best


def evaluate(train_df, order, checkpoint_path, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, ordering_score_fn = build_components(
        train_part,
        order,
        args.alpha,
        args.pop_weight,
        args.window,
        args.decay,
        args.artifact_weight,
        args.previous_share,
    )
    user_vectors, item_vectors, _ = load_lightgcn(checkpoint_path, train_part, device)

    def score(batch_users):
        return ordering_score_fn(batch_users) + args.lightgcn_weight * lightgcn_scores(
            batch_users, user_vectors, item_vectors
        )

    recs = topk_batched(score, users, profile, batch=args.eval_batch)
    result = recall_at_k(recs, gt)
    print(
        f"[validation] lightgcn_weight={args.lightgcn_weight:.2f} "
        f"Recall@20={result:.5f}"
    )
    return result


def create_submission(train_df, order, checkpoint_path, args, device):
    profile, ordering_score_fn = build_components(
        train_df,
        order,
        args.alpha,
        args.pop_weight,
        args.window,
        args.decay,
        args.artifact_weight,
        args.previous_share,
    )
    user_vectors, item_vectors, _ = load_lightgcn(checkpoint_path, train_df, device)

    def score(batch_users):
        return ordering_score_fn(batch_users) + args.lightgcn_weight * lightgcn_scores(
            batch_users, user_vectors, item_vectors
        )

    test_users = load_test_users()
    recs = topk_batched(score, test_users, profile, batch=args.eval_batch)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_ensemble",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lightgcn-weight", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.65)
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
    checkpoint_path = args.checkpoint or find_checkpoint(submit=args.submit)
    train_df = load_train()
    order = load_user_order()

    if args.tune:
        tune(train_df, order, checkpoint_path, args, device)
    elif args.submit:
        if "_full.pt" not in checkpoint_path.name:
            raise ValueError("submission requires a full-data LightGCN checkpoint")
        create_submission(train_df, order, checkpoint_path, args, device)
    else:
        evaluate(train_df, order, checkpoint_path, args, device)


if __name__ == "__main__":
    main()
