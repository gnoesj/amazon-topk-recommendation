"""Top-heavy listwise reranker with hard-negative mining.

The strong four-model union creates candidates. EASE, Review, SASRec and
Metadata provide reranking features. Training uses the highest-scoring wrong
candidates instead of random negatives and restores the best internal
validation-loss epoch before the untouched user evaluation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from zobbo0408_content_tfidf import build_item_features  # noqa: E402
from zobbo0408_enhanced_reranker import (  # noqa: E402
    EnhancedReranker,
    add_ease_to_base,
    build_auxiliary_models,
    candidate_batch,
    enhanced_features,
    recommend,
)
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_score_reranker import BASE_WEIGHTS, build_base_models, user_context  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


def cache_listwise_groups(
    users,
    gt,
    profile,
    base_fn,
    auxiliary_fn,
    contexts,
    args,
):
    """Keep every positive and the strongest wrong candidates per user."""
    groups = []
    positive_masks = []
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

            base_negative = np.column_stack(
                [scores[row, negative] for scores in base]
            )
            # Mine negatives that the established four-model ensemble ranks high.
            mining_score = base_negative[:, :4] @ BASE_WEIGHTS
            hard_count = min(args.hard_negatives, len(negative))
            hard_index = np.argpartition(
                -mining_score, hard_count - 1
            )[:hard_count]
            hard_negative = negative[hard_index]
            selected = np.concatenate((positive, hard_negative))

            base_selected = np.column_stack(
                [scores[row, selected] for scores in base]
            )
            auxiliary_selected = np.column_stack(
                [scores[row, selected] for scores in auxiliary]
            )
            groups.append(
                enhanced_features(
                    base_selected,
                    auxiliary_selected,
                    contexts[int(user)],
                )
            )
            mask = np.zeros(len(selected), dtype=bool)
            mask[: len(positive)] = True
            positive_masks.append(mask)

        completed = min(start + args.batch_users, len(users))
        if completed % 1600 < args.batch_users:
            print(f"[cache] users={completed:,}/{len(users):,}")

    max_length = max(len(group) for group in groups)
    feature_dim = groups[0].shape[1]
    features = np.zeros(
        (len(groups), max_length, feature_dim), dtype=np.float32
    )
    valid = np.zeros((len(groups), max_length), dtype=bool)
    positive = np.zeros((len(groups), max_length), dtype=bool)
    for index, (group, mask) in enumerate(zip(groups, positive_masks)):
        length = len(group)
        features[index, :length] = group
        valid[index, :length] = True
        positive[index, :length] = mask
    coverage = coverage_hits / max(coverage_total, 1)
    print(
        f"[cache] groups={len(groups):,} max_length={max_length} "
        f"candidate_recall={coverage:.5f}"
    )
    return features, valid, positive


def batch_loss(model, features, valid, positive, args):
    logits = model(features)
    valid_logits = logits.masked_fill(~valid, -torch.inf)
    positive_logits = logits.masked_fill(~positive, -torch.inf)

    # ListNet-style probability mass assigned to any relevant item.
    listwise = (
        torch.logsumexp(valid_logits, dim=1)
        - torch.logsumexp(positive_logits, dim=1)
    ).mean()

    # Extra top-heavy pressure against the currently strongest wrong items.
    negative_logits = logits.masked_fill(~(valid & ~positive), -torch.inf)
    hard_k = min(args.top_negatives, negative_logits.shape[1])
    hard_values = torch.topk(negative_logits, hard_k, dim=1).values
    hard_mask = torch.isfinite(hard_values)
    positive_anchor = torch.logsumexp(positive_logits, dim=1, keepdim=True)
    pairwise = F.softplus(hard_values - positive_anchor)
    discounts = 1.0 / torch.log2(
        torch.arange(
            2,
            hard_k + 2,
            device=features.device,
            dtype=features.dtype,
        )
    )
    weighted = pairwise * discounts[None, :] * hard_mask
    hard_loss = weighted.sum() / hard_mask.sum().clamp_min(1)
    return listwise + args.hard_weight * hard_loss, listwise, hard_loss


def evaluate_loss(model, features, valid, positive, indices, args, device):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(indices), args.train_batch):
            index = indices[start : start + args.train_batch]
            loss, _, _ = batch_loss(
                model,
                torch.from_numpy(features[index]).to(device),
                torch.from_numpy(valid[index]).to(device),
                torch.from_numpy(positive[index]).to(device),
                args,
            )
            values.append(float(loss))
    return float(np.mean(values))


def fit_listwise(model, features, valid, positive, args, device):
    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(len(features))
    cut = max(1, int(len(indices) * (1.0 - args.internal_val_ratio)))
    train_indices, validation_indices = indices[:cut], indices[cut:]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    best_loss = np.inf
    best_epoch = 0
    best_state = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_indices)
        losses, listwise_values, hard_values = [], [], []
        for start in range(0, len(train_indices), args.train_batch):
            index = train_indices[start : start + args.train_batch]
            feature_tensor = torch.from_numpy(features[index]).to(device)
            valid_tensor = torch.from_numpy(valid[index]).to(device)
            positive_tensor = torch.from_numpy(positive[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, listwise, hard = batch_loss(
                model,
                feature_tensor,
                valid_tensor,
                positive_tensor,
                args,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            listwise_values.append(float(listwise.detach()))
            hard_values.append(float(hard.detach()))
        validation_loss = evaluate_loss(
            model,
            features,
            valid,
            positive,
            validation_indices,
            args,
            device,
        )
        print(
            f"[reranker] epoch={epoch} loss={np.mean(losses):.5f} "
            f"listwise={np.mean(listwise_values):.5f} "
            f"hard={np.mean(hard_values):.5f} "
            f"internal_val={validation_loss:.5f}"
        )
        if validation_loss < best_loss - args.min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"[early-stop] best_epoch={best_epoch}")
                break
    if best_state is None:
        raise RuntimeError("No valid listwise checkpoint was produced")
    model.load_state_dict(best_state)
    print(f"[best] epoch={best_epoch} internal_val={best_loss:.5f}")
    return best_epoch, best_loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ease-checkpoint", type=Path)
    parser.add_argument(
        "--ease-mode",
        choices=("candidate", "feature"),
        default="feature",
    )
    parser.add_argument("--candidate-k", type=int, default=200)
    parser.add_argument("--hard-negatives", type=int, default=100)
    parser.add_argument("--top-negatives", type=int, default=20)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--internal-val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-users", type=int, default=128)
    parser.add_argument("--train-batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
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
    auxiliary_fn = build_auxiliary_models(train_part, args, device)
    contexts = user_context(train_part)

    users = np.array(sorted(gt), dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    cut = len(users) // 2
    gate_users, eval_users = users[:cut], users[cut:]
    features, valid, positive = cache_listwise_groups(
        gate_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
    )
    model = EnhancedReranker().to(device)
    best_epoch, best_loss = fit_listwise(
        model, features, valid, positive, args, device
    )
    reranked, baseline = recommend(
        model,
        eval_users,
        gt,
        profile,
        base_fn,
        auxiliary_fn,
        contexts,
        args,
        device,
    )
    eval_gt = {int(user): gt[int(user)] for user in eval_users}
    baseline_result = recall_at_k(baseline, eval_gt)
    result = recall_at_k(reranked, eval_gt)
    print(f"[baseline-same-users] Recall@20={baseline_result:.5f}")
    print(
        f"[validation] Listwise-Reranker Recall@20={result:.5f} "
        f"users={len(eval_users):,}"
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "best_epoch": best_epoch,
            "internal_val": best_loss,
            "validation": result,
            "baseline_same_users": baseline_result,
        },
        OUTPUT_DIR / "zobbo0408_listwise_reranker_validation.pt",
    )


if __name__ == "__main__":
    main()
