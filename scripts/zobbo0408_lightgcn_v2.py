"""Mini-batch LightGCN v2 for the Amazon Top-20 competition.

Unlike v1, this version performs several optimizer updates per epoch.

Validation only:
    python -u scripts/zobbo0408_lightgcn_v2.py --no-submit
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
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SEED  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_lightgcn import (  # noqa: E402
    LightGCN,
    build_normalized_graph,
    choose_device,
    evaluate_model,
    make_score_fn,
    sample_unseen_items,
    seed_everything,
    state_dict_on_cpu,
)


@dataclass
class TrainConfig:
    dim: int = 64
    layers: int = 2
    epochs: int = 60
    steps_per_epoch: int = 20
    batch_size: int = 8192
    lr: float = 0.001
    reg: float = 1e-4
    eval_every: int = 5
    patience: int = 5
    eval_batch: int = 512
    seed: int = SEED
    split: str = "random"
    device: str = "auto"


def fit(train_df, validation, config: TrainConfig, fixed_epochs: int | None = None):
    seed_everything(config.seed)
    device = choose_device(config.device)
    graph = build_normalized_graph(train_df, device)
    model = LightGCN(config.dim, config.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    rng = np.random.default_rng(config.seed)

    all_users = train_df["user_id"].to_numpy(dtype=np.int64)
    all_items = train_df["item_id"].to_numpy(dtype=np.int64)
    seen = user_item_sets(train_df)
    epochs = fixed_epochs if fixed_epochs is not None else config.epochs

    best_score = -1.0
    best_epoch = epochs
    best_state = None
    stale_evaluations = 0

    print(
        f"[device] {device}"
        + (f": {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "")
    )
    print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")

    for epoch in range(1, epochs + 1):
        started = time.time()
        total_loss = 0.0
        total_bpr = 0.0
        model.train()

        for _ in range(config.steps_per_epoch):
            indices = rng.integers(0, len(train_df), size=config.batch_size)
            users_np = all_users[indices]
            positive_np = all_items[indices]
            negative_np = sample_unseen_items(users_np, seen, rng)
            users = torch.from_numpy(users_np).long().to(device)
            positive = torch.from_numpy(positive_np).long().to(device)
            negative = torch.from_numpy(negative_np).long().to(device)

            optimizer.zero_grad(set_to_none=True)
            user_vectors, item_vectors = model.propagate(graph)
            positive_score = (user_vectors[users] * item_vectors[positive]).sum(dim=1)
            negative_score = (user_vectors[users] * item_vectors[negative]).sum(dim=1)
            bpr_loss = F.softplus(negative_score - positive_score).mean()

            ego_user = model.user_embedding(users)
            ego_positive = model.item_embedding(positive)
            ego_negative = model.item_embedding(negative)
            reg_loss = (
                ego_user.square().sum()
                + ego_positive.square().sum()
                + ego_negative.square().sum()
            ) / (2.0 * config.batch_size)
            loss = bpr_loss + config.reg * reg_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item()
            total_bpr += bpr_loss.detach().item()

        print(
            f"[epoch {epoch:03d}/{epochs}] "
            f"loss={total_loss / config.steps_per_epoch:.5f} "
            f"bpr={total_bpr / config.steps_per_epoch:.5f} "
            f"updates={config.steps_per_epoch} time={time.time() - started:.1f}s"
        )

        should_evaluate = validation is not None and (
            epoch == 1 or epoch % config.eval_every == 0 or epoch == epochs
        )
        if should_evaluate:
            score = evaluate_model(model, graph, train_df, validation, config)
            print(f"[validation] epoch={epoch} Recall@20={score:.5f}")
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = state_dict_on_cpu(model)
                stale_evaluations = 0
            else:
                stale_evaluations += 1
                if stale_evaluations >= config.patience:
                    print("[early-stop] validation did not improve")
                    break

    if validation is not None and best_state is not None:
        model.load_state_dict(best_state)
    return model, graph, best_epoch, best_score


def save_checkpoint(model, config, epoch, score, name):
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    path = output_dir / f"{stamp}_zobbo0408_lightgcn_v2_{name}.pt"
    torch.save(
        {
            "model_state": state_dict_on_cpu(model),
            "config": asdict(config),
            "epoch": epoch,
            "recall_at_20": score,
        },
        path,
    )
    print(f"[checkpoint] {path}")
    return path


def create_submission(model, graph, train_df, config):
    model.eval()
    with torch.no_grad():
        user_vectors, item_vectors = model.propagate(graph)
    test_users = load_test_users()
    recs = topk_batched(
        make_score_fn(user_vectors, item_vectors),
        test_users,
        to_csr(train_df),
        batch=config.eval_batch,
    )
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_lightgcn_v2",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.dim, args.epochs, args.steps_per_epoch, args.batch_size) < 1:
        raise ValueError("dim, epochs, steps-per-epoch, and batch-size must be positive")
    if args.layers < 0:
        raise ValueError("layers must be non-negative")
    config = TrainConfig(
        dim=args.dim,
        layers=args.layers,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        reg=args.reg,
        eval_every=args.eval_every,
        patience=args.patience,
        eval_batch=args.eval_batch,
        seed=args.seed,
        split=args.split,
        device=args.device,
    )

    train_df = load_train()
    train_part, validation = split_per_user(train_df, mode=config.split)
    print(
        f"[split] mode={config.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    model, graph, best_epoch, best_score = fit(train_part, validation, config)
    print(f"[best] epoch={best_epoch} Recall@20={best_score:.5f}")
    save_checkpoint(model, config, best_epoch, best_score, "validation")

    if args.no_submit:
        return

    print(f"[full-train] retraining for {best_epoch} epochs")
    full_model, full_graph, _, _ = fit(
        train_df,
        validation=None,
        config=config,
        fixed_epochs=best_epoch,
    )
    save_checkpoint(full_model, config, best_epoch, best_score, "full")
    create_submission(full_model, full_graph, train_df, config)


if __name__ == "__main__":
    main()
