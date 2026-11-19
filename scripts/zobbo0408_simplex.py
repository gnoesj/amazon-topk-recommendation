"""SimpleX for the Amazon Top-20 recommendation competition.

This implementation follows the core design from the CIKM 2021 paper:

- mean-pool each user's interacted item embeddings;
- mix the pooled history with a learned user embedding;
- score with cosine similarity;
- train with cosine contrastive loss (CCL) and many random negatives.

Examples
--------
Local validation only (recommended first run):
    python -u scripts/zobbo0408_simplex.py --no-submit

Validation, full-data retraining, and submission creation:
    python -u scripts/zobbo0408_simplex.py
"""
from __future__ import annotations

import argparse
import copy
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

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


PAD_ITEM = N_ITEMS


@dataclass
class TrainConfig:
    dim: int = 64
    max_history: int = 100
    gamma: float = 0.5
    margin: float = 0.4
    negative_weight: float = 300.0
    negatives: int = 100
    epochs: int = 40
    batch_size: int = 2048
    lr: float = 1e-3
    reg: float = 1e-8
    dropout: float = 0.1
    eval_every: int = 5
    patience: int = 4
    eval_batch: int = 512
    seed: int = SEED
    split: str = "random"
    device: str = "auto"
    exclude_seen_negatives: bool = True


class SimpleX(nn.Module):
    """Two-tower SimpleX with mean history aggregation and CCL."""

    def __init__(self, config: TrainConfig):
        super().__init__()
        self.gamma = config.gamma
        self.margin = config.margin
        self.negative_weight = config.negative_weight
        self.user_embedding = nn.Embedding(N_USERS, config.dim)
        self.item_embedding = nn.Embedding(
            N_ITEMS + 1,
            config.dim,
            padding_idx=PAD_ITEM,
        )
        self.history_map = nn.Linear(config.dim, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.xavier_normal_(self.user_embedding.weight)
        nn.init.xavier_normal_(self.item_embedding.weight[:-1])
        nn.init.xavier_normal_(self.history_map.weight)
        with torch.no_grad():
            self.item_embedding.weight[PAD_ITEM].zero_()

    def user_vectors(
        self,
        users: torch.Tensor,
        history_items: torch.Tensor,
        history_lengths: torch.Tensor,
        apply_dropout: bool,
    ) -> torch.Tensor:
        user_e = self.user_embedding(users)
        history_e = self.item_embedding(history_items)
        pooled = history_e.sum(dim=1) / history_lengths.clamp_min(1).unsqueeze(1)
        combined = self.gamma * user_e + (1.0 - self.gamma) * self.history_map(pooled)
        if apply_dropout:
            combined = self.dropout(combined)
        return combined

    def ccl_loss(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
        history_items: torch.Tensor,
        history_lengths: torch.Tensor,
        reg_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        user_e = self.user_vectors(
            users,
            history_items,
            history_lengths,
            apply_dropout=True,
        )
        positive_e = self.item_embedding(positives)
        negative_e = self.item_embedding(negatives)

        user_unit = F.normalize(user_e, dim=1)
        positive_score = (user_unit * F.normalize(positive_e, dim=1)).sum(dim=1)
        negative_score = torch.einsum(
            "bd,bnd->bn",
            user_unit,
            F.normalize(negative_e, dim=2),
        )

        positive_loss = (1.0 - positive_score).mean()
        negative_loss = F.relu(negative_score - self.margin).mean()
        ccl = positive_loss + self.negative_weight * negative_loss

        sampled_reg = (
            self.user_embedding(users).square().mean()
            + positive_e.square().mean()
            + negative_e.square().mean()
            + self.history_map.weight.square().mean()
        )
        loss = ccl + reg_weight * sampled_reg
        return loss, positive_loss, negative_loss, sampled_reg

    @torch.inference_mode()
    def score_all_items(
        self,
        users: np.ndarray,
        histories: torch.Tensor,
        history_lengths: torch.Tensor,
        device: torch.device,
    ) -> np.ndarray:
        user_ids = torch.as_tensor(users, dtype=torch.long, device=device)
        history = histories[user_ids]
        lengths = history_lengths[user_ids]
        user_e = self.user_vectors(user_ids, history, lengths, apply_dropout=False)
        user_e = F.normalize(user_e, dim=1)
        item_e = F.normalize(self.item_embedding.weight[:N_ITEMS], dim=1)
        return (user_e @ item_e.T).float().cpu().numpy()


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


def state_dict_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def build_history_matrix(train_df, max_history: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build recent-first padded histories for every user."""
    if max_history < 1:
        raise ValueError("max_history must be at least 1")
    ordered = train_df.sort_values(
        ["user_id", "timestamp"],
        ascending=[True, False],
        kind="mergesort",
    )
    histories = np.full((N_USERS, max_history), PAD_ITEM, dtype=np.int64)
    lengths = np.zeros(N_USERS, dtype=np.int64)
    for user, group in ordered.groupby("user_id", sort=False):
        items = group["item_id"].to_numpy(dtype=np.int64)[:max_history]
        histories[int(user), : len(items)] = items
        lengths[int(user)] = len(items)
    return torch.from_numpy(histories), torch.from_numpy(lengths)


def sample_negatives(
    batch_size: int,
    negative_count: int,
    batch_histories: torch.Tensor,
    device: torch.device,
    exclude_seen: bool,
) -> torch.Tensor:
    negatives = torch.randint(
        0,
        N_ITEMS,
        (batch_size, negative_count),
        device=device,
    )
    if not exclude_seen:
        return negatives

    bad = (negatives.unsqueeze(2) == batch_histories.unsqueeze(1)).any(dim=2)
    while bool(bad.any()):
        negatives[bad] = torch.randint(
            0,
            N_ITEMS,
            (int(bad.sum().item()),),
            device=device,
        )
        bad = (negatives.unsqueeze(2) == batch_histories.unsqueeze(1)).any(dim=2)
    return negatives


def make_score_fn(
    model: SimpleX,
    histories: torch.Tensor,
    history_lengths: torch.Tensor,
    device: torch.device,
):
    model.eval()
    return lambda users: model.score_all_items(
        users,
        histories,
        history_lengths,
        device,
    )


def evaluate(
    model: SimpleX,
    train_part,
    validation,
    histories: torch.Tensor,
    history_lengths: torch.Tensor,
    device: torch.device,
    eval_batch: int,
) -> float:
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(
        make_score_fn(model, histories, history_lengths, device),
        users,
        to_csr(train_part),
        batch=eval_batch,
    )
    return recall_at_k(recs, gt)


def fit(
    train_df,
    config: TrainConfig,
    device: torch.device,
    validation=None,
    fixed_epochs: int | None = None,
) -> tuple[SimpleX, int, float | None]:
    seed_everything(config.seed)
    model = SimpleX(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    histories_cpu, lengths_cpu = build_history_matrix(train_df, config.max_history)
    histories = histories_cpu.to(device)
    lengths = lengths_cpu.to(device)

    users_np = train_df["user_id"].to_numpy(dtype=np.int64)
    positives_np = train_df["item_id"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(config.seed)
    epochs = fixed_epochs if fixed_epochs is not None else config.epochs

    best_score = -1.0
    best_epoch = epochs
    best_state = None
    stale_evaluations = 0

    history_sizes = lengths_cpu.numpy()
    print(
        f"[history] max={config.max_history} mean={history_sizes.mean():.2f} "
        f"capped={(history_sizes == config.max_history).sum():,}"
    )

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(len(train_df))
        loss_sum = 0.0
        positive_sum = 0.0
        negative_sum = 0.0
        active_batches = 0
        batches = 0

        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            users = torch.as_tensor(users_np[indices], dtype=torch.long, device=device)
            positives = torch.as_tensor(
                positives_np[indices],
                dtype=torch.long,
                device=device,
            )
            batch_histories = histories[users]
            batch_lengths = lengths[users]
            negatives = sample_negatives(
                len(indices),
                config.negatives,
                batch_histories,
                device,
                config.exclude_seen_negatives,
            )

            optimizer.zero_grad(set_to_none=True)
            loss, positive_loss, negative_loss, _ = model.ccl_loss(
                users,
                positives,
                negatives,
                batch_histories,
                batch_lengths,
                config.reg,
            )
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach())
            positive_sum += float(positive_loss.detach())
            negative_sum += float(negative_loss.detach())
            active_batches += int(float(negative_loss.detach()) > 0.0)
            batches += 1

        elapsed = time.perf_counter() - started
        print(
            f"[epoch {epoch:03d}/{epochs}] loss={loss_sum / batches:.5f} "
            f"positive={positive_sum / batches:.5f} "
            f"negative={negative_sum / batches:.6f} "
            f"active_batches={active_batches}/{batches} time={elapsed:.1f}s"
        )

        should_evaluate = validation is not None and (
            epoch == 1 or epoch % config.eval_every == 0 or epoch == epochs
        )
        if should_evaluate:
            score = evaluate(
                model,
                train_df,
                validation,
                histories,
                lengths,
                device,
                config.eval_batch,
            )
            print(f"[validation] epoch={epoch} Recall@20={score:.5f}")
            if score > best_score + 1e-8:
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
    return model, best_epoch, (best_score if best_state is not None else None)


def save_checkpoint(
    model: SimpleX,
    config: TrainConfig,
    epoch: int,
    score: float | None,
    label: str,
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{stamp}_zobbo0408_simplex_{label}.pt"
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--max-history", type=int, default=100)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.4)
    parser.add_argument("--negative-weight", type=float, default=300.0)
    parser.add_argument("--negatives", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--reg", type=float, default=1e-8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--allow-seen-negatives",
        action="store_true",
        help="Faster paper-style sampling that may rarely draw a known item.",
    )
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def validate_config(config: TrainConfig) -> None:
    if not 0.0 <= config.gamma <= 1.0:
        raise ValueError("--gamma must be between 0 and 1")
    if not 0.0 <= config.margin <= 1.0:
        raise ValueError("--margin must be between 0 and 1")
    if config.negatives < 1:
        raise ValueError("--negatives must be at least 1")
    if config.batch_size < 1 or config.epochs < 1:
        raise ValueError("--batch-size and --epochs must be at least 1")


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        dim=args.dim,
        max_history=args.max_history,
        gamma=args.gamma,
        margin=args.margin,
        negative_weight=args.negative_weight,
        negatives=args.negatives,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        reg=args.reg,
        dropout=args.dropout,
        eval_every=args.eval_every,
        patience=args.patience,
        eval_batch=args.eval_batch,
        seed=args.seed,
        split=args.split,
        device=args.device,
        exclude_seen_negatives=not args.allow_seen_negatives,
    )
    validate_config(config)
    device = choose_device(config.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"[device] {device}: {torch.cuda.get_device_name(device)}")
    else:
        print(f"[device] {device}")
    print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")

    train = load_train()
    train_part, validation = split_per_user(
        train,
        mode=config.split,
        seed=config.seed,
    )
    print(
        f"[split] mode={config.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )

    model, best_epoch, best_score = fit(
        train_part,
        config,
        device,
        validation=validation,
    )
    print(f"[best] epoch={best_epoch} Recall@20={best_score:.5f}")
    save_checkpoint(model, config, best_epoch, best_score, "validation")

    if args.no_submit:
        return

    print(f"[retrain] full interactions={len(train):,} epochs={best_epoch}")
    full_config = copy.copy(config)
    full_config.epochs = best_epoch
    full_model, _, _ = fit(
        train,
        full_config,
        device,
        validation=None,
        fixed_epochs=best_epoch,
    )
    save_checkpoint(full_model, full_config, best_epoch, best_score, "full")

    full_histories, full_lengths = build_history_matrix(train, config.max_history)
    full_histories = full_histories.to(device)
    full_lengths = full_lengths.to(device)
    test_users = load_test_users()
    recs = topk_batched(
        make_score_fn(
            full_model,
            full_histories,
            full_lengths,
            device,
        ),
        test_users,
        to_csr(train),
        batch=config.eval_batch,
    )
    name = (
        f"zobbo0408_simplex_d{config.dim}_n{config.negatives}_"
        f"m{config.margin:g}_g{config.gamma:g}_e{best_epoch}"
    )
    save_submission(recs, test_users, name, seen=user_item_sets(train))


if __name__ == "__main__":
    main()
