"""GPU BPR matrix factorization for the Amazon Top-20 competition.

Course concepts used:
- latent user/item factors and regularization (Lecture 15)
- item popularity bias (Lecture 15)
- implicit feedback, negative sampling, and pairwise BPR loss (Lecture 16)
- ranking evaluation with Recall@20 (Lecture 16 / competition metric)

Examples
--------
Local validation only:
    python scripts/zobbo0408_bpr_mf.py --no-submit

Quick smoke run:
    python scripts/zobbo0408_bpr_mf.py --epochs 2 --eval-every 1 --no-submit

Validation, retraining on all interactions, and submission creation:
    python scripts/zobbo0408_bpr_mf.py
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


@dataclass
class TrainConfig:
    dim: int = 64
    epochs: int = 30
    batch_size: int = 32768
    lr: float = 0.01
    reg: float = 5e-5
    negatives: int = 1
    negative_sampling: str = "popularity"
    popularity_alpha: float = 0.75
    eval_every: int = 5
    patience: int = 3
    eval_batch: int = 512
    seed: int = SEED
    split: str = "random"
    device: str = "auto"


class BPRMatrixFactorization(nn.Module):
    """User/item latent factors with a learned item popularity bias."""

    def __init__(self, n_users: int, n_items: int, dim: int):
        super().__init__()
        self.user_factors = nn.Embedding(n_users, dim)
        self.item_factors = nn.Embedding(n_items, dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_factors.weight, std=0.05)
        nn.init.normal_(self.item_factors.weight, std=0.05)
        nn.init.zeros_(self.item_bias.weight)

    def score_pairs(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        interaction = (self.user_factors(users) * self.item_factors(items)).sum(dim=1)
        return interaction + self.item_bias(items).squeeze(1)

    @torch.inference_mode()
    def score_all_items(self, users: np.ndarray, device: torch.device) -> np.ndarray:
        user_tensor = torch.as_tensor(users, dtype=torch.long, device=device)
        scores = self.user_factors(user_tensor) @ self.item_factors.weight.T
        scores = scores + self.item_bias.weight.squeeze(1)
        return scores.float().cpu().numpy()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return device


def sample_unseen_items(
    users: np.ndarray,
    seen: dict[int, set[int]],
    rng: np.random.Generator,
    probabilities: np.ndarray | None,
) -> np.ndarray:
    """Uniformly sample items not observed for each user.

    The matrix is only 0.087% dense, so rejection normally finishes in one pass.
    """
    if probabilities is None:
        negatives = rng.integers(0, N_ITEMS, size=len(users), dtype=np.int64)
    else:
        negatives = rng.choice(N_ITEMS, size=len(users), p=probabilities).astype(np.int64)
    bad = np.fromiter(
        (int(item) in seen[int(user)] for user, item in zip(users, negatives)),
        dtype=np.bool_,
        count=len(users),
    )
    while bad.any():
        if probabilities is None:
            replacements = rng.integers(0, N_ITEMS, size=int(bad.sum()), dtype=np.int64)
        else:
            replacements = rng.choice(N_ITEMS, size=int(bad.sum()), p=probabilities).astype(np.int64)
        negatives[bad] = replacements
        bad_indices = np.flatnonzero(bad)
        bad[bad_indices] = np.fromiter(
            (
                int(negatives[idx]) in seen[int(users[idx])]
                for idx in bad_indices
            ),
            dtype=np.bool_,
            count=len(bad_indices),
        )
    return negatives


def state_dict_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def make_score_fn(model: BPRMatrixFactorization, device: torch.device):
    model.eval()
    return lambda users: model.score_all_items(users, device)


def evaluate(
    model: BPRMatrixFactorization,
    train_part,
    val_part,
    device: torch.device,
    eval_batch: int,
) -> float:
    gt = gt_from_df(val_part)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(
        make_score_fn(model, device),
        users,
        to_csr(train_part),
        batch=eval_batch,
    )
    return recall_at_k(recs, gt)


def fit(
    train_df,
    config: TrainConfig,
    device: torch.device,
    val_df=None,
) -> tuple[BPRMatrixFactorization, int, float | None]:
    seed_everything(config.seed)
    rng = np.random.default_rng(config.seed)
    model = BPRMatrixFactorization(N_USERS, N_ITEMS, config.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    users = train_df["user_id"].to_numpy(dtype=np.int64)
    positives = train_df["item_id"].to_numpy(dtype=np.int64)
    seen = user_item_sets(train_df)
    n_rows = len(train_df)
    negative_probabilities = None
    if config.negative_sampling == "popularity":
        popularity = np.bincount(positives, minlength=N_ITEMS).astype(np.float64)
        popularity = np.power(popularity + 1e-12, config.popularity_alpha)
        negative_probabilities = popularity / popularity.sum()

    best_score = -1.0
    best_epoch = config.epochs
    best_state = None
    stale_evals = 0

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(n_rows)
        loss_total = 0.0
        rank_total = 0.0
        batches = 0

        for start in range(0, n_rows, config.batch_size):
            index = order[start : start + config.batch_size]
            batch_users = users[index]
            batch_pos = positives[index]

            if config.negatives > 1:
                batch_users = np.repeat(batch_users, config.negatives)
                batch_pos = np.repeat(batch_pos, config.negatives)
            batch_neg = sample_unseen_items(
                batch_users,
                seen,
                rng,
                negative_probabilities,
            )

            u = torch.as_tensor(batch_users, dtype=torch.long, device=device)
            i = torch.as_tensor(batch_pos, dtype=torch.long, device=device)
            j = torch.as_tensor(batch_neg, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            pos_scores = model.score_pairs(u, i)
            neg_scores = model.score_pairs(u, j)
            rank_loss = F.softplus(neg_scores - pos_scores).mean()

            user_vec = model.user_factors(u)
            pos_vec = model.item_factors(i)
            neg_vec = model.item_factors(j)
            sampled_l2 = (
                user_vec.square().sum(dim=1)
                + pos_vec.square().sum(dim=1)
                + neg_vec.square().sum(dim=1)
                + model.item_bias(i).squeeze(1).square()
                + model.item_bias(j).squeeze(1).square()
            ).mean()
            loss = rank_loss + config.reg * sampled_l2
            loss.backward()
            optimizer.step()

            loss_total += float(loss.detach())
            rank_total += float(rank_loss.detach())
            batches += 1

        elapsed = time.perf_counter() - started
        print(
            f"[epoch {epoch:02d}/{config.epochs}] "
            f"loss={loss_total / batches:.5f} "
            f"bpr={rank_total / batches:.5f} time={elapsed:.1f}s"
        )

        should_evaluate = val_df is not None and (
            epoch == 1 or epoch % config.eval_every == 0 or epoch == config.epochs
        )
        if should_evaluate:
            score = evaluate(model, train_df, val_df, device, config.eval_batch)
            print(f"[validation] epoch={epoch} Recall@20={score:.5f}")
            if score > best_score + 1e-8:
                best_score = score
                best_epoch = epoch
                best_state = state_dict_on_cpu(model)
                stale_evals = 0
            else:
                stale_evals += 1
                if stale_evals >= config.patience:
                    print(f"[early-stop] no improvement for {stale_evals} evaluations")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, (best_score if best_state is not None else None)


def save_checkpoint(
    model: BPRMatrixFactorization,
    config: TrainConfig,
    best_epoch: int,
    best_score: float | None,
    label: str,
) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{stamp}_zobbo0408_bpr_mf_{label}.pt"
    torch.save(
        {
            "state_dict": state_dict_on_cpu(model),
            "config": asdict(config),
            "best_epoch": best_epoch,
            "best_recall_at_20": best_score,
        },
        path,
    )
    print(f"[checkpoint] {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--reg", type=float, default=5e-5)
    parser.add_argument("--negatives", type=int, default=1)
    parser.add_argument(
        "--negative-sampling",
        choices=("uniform", "popularity"),
        default="popularity",
    )
    parser.add_argument("--popularity-alpha", type=float, default=0.75)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        dim=args.dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        reg=args.reg,
        negatives=args.negatives,
        negative_sampling=args.negative_sampling,
        popularity_alpha=args.popularity_alpha,
        eval_every=args.eval_every,
        patience=args.patience,
        eval_batch=args.eval_batch,
        seed=args.seed,
        split=args.split,
        device=args.device,
    )
    if config.negatives < 1:
        raise ValueError("--negatives must be at least 1")

    device = choose_device(config.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"[device] {device}: {torch.cuda.get_device_name(device)}")
    else:
        print(f"[device] {device}")
    print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")

    train = load_train()
    train_part, val_part = split_per_user(train, mode=config.split, seed=config.seed)
    print(
        f"[split] mode={config.split} train={len(train_part):,} "
        f"validation={len(val_part):,}"
    )

    model, best_epoch, best_score = fit(train_part, config, device, val_part)
    print(f"[best] epoch={best_epoch} Recall@20={best_score:.5f}")
    save_checkpoint(model, config, best_epoch, best_score, "validation")

    if args.no_submit:
        return

    print(f"[retrain] full interactions={len(train):,}, epochs={best_epoch}")
    full_config = copy.copy(config)
    full_config.epochs = best_epoch
    full_model, _, _ = fit(train, full_config, device, val_df=None)
    save_checkpoint(full_model, full_config, best_epoch, best_score, "full")

    test_users = load_test_users()
    recs = topk_batched(
        make_score_fn(full_model, device),
        test_users,
        to_csr(train),
        batch=config.eval_batch,
    )
    submission_name = f"zobbo0408_bpr_mf_d{config.dim}_e{best_epoch}"
    save_submission(recs, test_users, submission_name, seen=user_item_sets(train))


if __name__ == "__main__":
    main()
