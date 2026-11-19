"""LightGCN for the Amazon Top-20 recommendation competition.

Examples
--------
Local validation only:
    python -u scripts/zobbo0408_lightgcn.py --no-submit

Validation, full-data retraining, and submission creation:
    python -u scripts/zobbo0408_lightgcn.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, N_USERS, SEED  # noqa: E402
from src.data import (  # noqa: E402
    load_test_users,
    load_train,
    to_csr,
    user_item_sets,
)
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


@dataclass
class TrainConfig:
    dim: int = 64
    layers: int = 3
    epochs: int = 240
    samples_per_epoch: int = 300_000
    lr: float = 0.01
    reg: float = 1e-4
    eval_every: int = 20
    patience: int = 6
    eval_batch: int = 512
    seed: int = SEED
    split: str = "random"
    device: str = "auto"


class LightGCN(nn.Module):
    """ID embeddings propagated over a normalized user-item graph."""

    def __init__(self, dim: int, layers: int):
        super().__init__()
        self.layers = layers
        self.user_embedding = nn.Embedding(N_USERS, dim)
        self.item_embedding = nn.Embedding(N_ITEMS, dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def propagate(self, graph: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ego = torch.cat((self.user_embedding.weight, self.item_embedding.weight), dim=0)
        representations = [ego]
        current = ego
        for _ in range(self.layers):
            current = torch.sparse.mm(graph, current)
            representations.append(current)
        final = torch.stack(representations, dim=0).mean(dim=0)
        return final[:N_USERS], final[N_USERS:]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def build_normalized_graph(train_df, device: torch.device) -> torch.Tensor:
    """Build D^-1/2 A D^-1/2 for the bipartite user-item graph."""
    users = train_df["user_id"].to_numpy(dtype=np.int64)
    item_nodes = train_df["item_id"].to_numpy(dtype=np.int64) + N_USERS
    rows = np.concatenate((users, item_nodes))
    cols = np.concatenate((item_nodes, users))
    degree = np.bincount(rows, minlength=N_USERS + N_ITEMS).astype(np.float32)
    degree = np.maximum(degree, 1.0)
    values = 1.0 / np.sqrt(degree[rows] * degree[cols])
    indices = torch.from_numpy(np.stack((rows, cols))).long()
    values_tensor = torch.from_numpy(values.astype(np.float32))
    graph = torch.sparse_coo_tensor(
        indices,
        values_tensor,
        size=(N_USERS + N_ITEMS, N_USERS + N_ITEMS),
    ).coalesce()
    return graph.to(device)


def sample_unseen_items(
    users: np.ndarray,
    seen: dict[int, set[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniformly sample items that each user has not interacted with."""
    negatives = rng.integers(0, N_ITEMS, size=len(users), dtype=np.int64)
    bad = np.fromiter(
        (int(item) in seen[int(user)] for user, item in zip(users, negatives)),
        dtype=bool,
        count=len(users),
    )
    while bad.any():
        negatives[bad] = rng.integers(0, N_ITEMS, size=int(bad.sum()), dtype=np.int64)
        bad_indices = np.flatnonzero(bad)
        bad[bad_indices] = np.fromiter(
            (
                int(negatives[index]) in seen[int(users[index])]
                for index in bad_indices
            ),
            dtype=bool,
            count=len(bad_indices),
        )
    return negatives


def state_dict_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def make_score_fn(user_vectors: torch.Tensor, item_vectors: torch.Tensor):
    device = user_vectors.device

    def score(users):
        user_ids = torch.as_tensor(users, dtype=torch.long, device=device)
        with torch.no_grad():
            scores = user_vectors[user_ids] @ item_vectors.T
        return scores.float().cpu().numpy()

    return score


def evaluate_model(model, graph, train_part, validation, config) -> float:
    model.eval()
    with torch.no_grad():
        user_vectors, item_vectors = model.propagate(graph)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(
        make_score_fn(user_vectors, item_vectors),
        users,
        to_csr(train_part),
        batch=config.eval_batch,
    )
    return recall_at_k(recs, gt)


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
    sample_count = min(config.samples_per_epoch, len(train_df))

    best_score = -1.0
    best_epoch = epochs
    best_state = None
    stale_evaluations = 0

    print(f"[device] {device}" + (f": {torch.cuda.get_device_name(device)}" if device.type == "cuda" else ""))
    print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")

    for epoch in range(1, epochs + 1):
        started = time.time()
        indices = rng.choice(len(train_df), size=sample_count, replace=False)
        users_np = all_users[indices]
        positive_np = all_items[indices]
        negative_np = sample_unseen_items(users_np, seen, rng)
        users = torch.from_numpy(users_np).long().to(device)
        positive = torch.from_numpy(positive_np).long().to(device)
        negative = torch.from_numpy(negative_np).long().to(device)

        model.train()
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
        ) / (2.0 * sample_count)
        loss = bpr_loss + config.reg * reg_loss
        loss.backward()
        optimizer.step()
        print(
            f"[epoch {epoch:03d}/{epochs}] loss={loss.item():.5f} "
            f"bpr={bpr_loss.item():.5f} time={time.time() - started:.1f}s"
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
    path = output_dir / f"{stamp}_zobbo0408_lightgcn_{name}.pt"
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
        "zobbo0408_lightgcn",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--samples-per-epoch", type=int, default=300_000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dim < 1 or args.layers < 0 or args.epochs < 1:
        raise ValueError("dim/epochs must be positive and layers must be non-negative")
    if args.samples_per_epoch < 1:
        raise ValueError("samples-per-epoch must be positive")
    config = TrainConfig(
        dim=args.dim,
        layers=args.layers,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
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
