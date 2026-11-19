"""MultVAE for implicit Top-20 recommendation."""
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

from src.config import N_ITEMS, SEED  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


@dataclass
class TrainConfig:
    hidden: int = 600
    latent: int = 200
    dropout: float = 0.5
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    anneal_cap: float = 0.2
    anneal_steps: int = 2000
    eval_every: int = 5
    patience: int = 4
    eval_batch: int = 256
    seed: int = SEED
    split: str = "random"
    device: str = "auto"


class MultVAE(nn.Module):
    def __init__(self, hidden: int, latent: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.encoder = nn.Linear(N_ITEMS, hidden)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.decoder_hidden = nn.Linear(latent, hidden)
        self.decoder = nn.Linear(hidden, N_ITEMS)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in (self.encoder, self.mu, self.logvar, self.decoder_hidden, self.decoder):
            nn.init.xavier_normal_(layer.weight)
            nn.init.normal_(layer.bias, std=0.001)

    def forward(self, x: torch.Tensor, sample: bool = True):
        normalized = F.normalize(x, p=2, dim=1)
        hidden = torch.tanh(self.encoder(F.dropout(normalized, self.dropout, self.training)))
        mu = self.mu(hidden)
        logvar = self.logvar(hidden)
        if sample and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        decoded = torch.tanh(self.decoder_hidden(z))
        logits = self.decoder(decoded)
        return logits, mu, logvar


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def state_dict_on_cpu(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def make_score_fn(model, interaction, device):
    def score(users):
        x = torch.from_numpy(interaction[users].toarray()).float().to(device)
        model.eval()
        with torch.no_grad():
            logits, _, _ = model(x, sample=False)
        return logits.float().cpu().numpy()

    return score


def evaluate_model(model, interaction, validation, config, device):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(
        make_score_fn(model, interaction, device),
        users,
        interaction,
        batch=config.eval_batch,
    )
    return recall_at_k(recs, gt)


def fit(train_df, validation, config, fixed_epochs=None):
    seed_everything(config.seed)
    device = choose_device(config.device)
    interaction = to_csr(train_df)
    model = MultVAE(config.hidden, config.latent, config.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    rng = np.random.default_rng(config.seed)
    users = np.flatnonzero(np.diff(interaction.indptr) > 0).astype(np.int32)
    epochs = fixed_epochs if fixed_epochs is not None else config.epochs
    update_count = 0
    best_score, best_epoch, best_state = -1.0, epochs, None
    stale = 0

    print(
        f"[device] {device}"
        + (f": {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "")
    )
    print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")

    for epoch in range(1, epochs + 1):
        started = time.time()
        rng.shuffle(users)
        model.train()
        total_loss = total_recon = total_kl = 0.0
        batches = 0
        for start in range(0, len(users), config.batch_size):
            batch_users = users[start : start + config.batch_size]
            x = torch.from_numpy(interaction[batch_users].toarray()).float().to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model(x, sample=True)
            reconstruction = -(F.log_softmax(logits, dim=1) * x).sum(dim=1).mean()
            kl = -0.5 * (1.0 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()
            anneal = min(config.anneal_cap, update_count / max(config.anneal_steps, 1))
            loss = reconstruction + anneal * kl
            loss.backward()
            optimizer.step()
            update_count += 1
            batches += 1
            total_loss += loss.detach().item()
            total_recon += reconstruction.detach().item()
            total_kl += kl.detach().item()
        print(
            f"[epoch {epoch:03d}/{epochs}] loss={total_loss / batches:.4f} "
            f"recon={total_recon / batches:.4f} kl={total_kl / batches:.4f} "
            f"anneal={anneal:.4f} time={time.time() - started:.1f}s"
        )

        should_evaluate = validation is not None and (
            epoch == 1 or epoch % config.eval_every == 0 or epoch == epochs
        )
        if should_evaluate:
            score = evaluate_model(model, interaction, validation, config, device)
            print(f"[validation] epoch={epoch} Recall@20={score:.5f}")
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = state_dict_on_cpu(model)
                stale = 0
            else:
                stale += 1
                if stale >= config.patience:
                    print("[early-stop] validation did not improve")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, interaction, best_epoch, best_score


def save_checkpoint(model, config, epoch, score, name):
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    path = output_dir / f"{stamp}_zobbo0408_multvae_{name}.pt"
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


def create_submission(model, interaction, train_df, config, device):
    test_users = load_test_users()
    recs = topk_batched(
        make_score_fn(model, interaction, device),
        test_users,
        interaction,
        batch=config.eval_batch,
    )
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_multvae",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=600)
    parser.add_argument("--latent", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--anneal-cap", type=float, default=0.2)
    parser.add_argument("--anneal-steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = TrainConfig(
        hidden=args.hidden,
        latent=args.latent,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        anneal_cap=args.anneal_cap,
        anneal_steps=args.anneal_steps,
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
    model, interaction, best_epoch, best_score = fit(train_part, validation, config)
    print(f"[best] epoch={best_epoch} Recall@20={best_score:.5f}")
    save_checkpoint(model, config, best_epoch, best_score, "validation")
    if args.no_submit:
        return
    print(f"[full-train] retraining for {best_epoch} epochs")
    full_model, full_interaction, _, _ = fit(
        train_df, validation=None, config=config, fixed_epochs=best_epoch
    )
    save_checkpoint(full_model, config, best_epoch, best_score, "full")
    create_submission(full_model, full_interaction, train_df, config, choose_device(config.device))


if __name__ == "__main__":
    main()
