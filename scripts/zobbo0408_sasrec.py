"""Timestamp-aware SASRec sequential recommender using only competition data."""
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402


@dataclass
class Config:
    dim: int = 64
    max_len: int = 50
    layers: int = 2
    heads: int = 2
    dropout: float = 0.2
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    eval_every: int = 5
    patience: int = 4
    eval_batch: int = 256
    seed: int = SEED
    split: str = "temporal"
    device: str = "auto"
    padding_fix: bool = True


def build_sequences(df) -> list[list[int]]:
    ordered = df.sort_values(["user_id", "timestamp"], kind="mergesort")
    grouped = ordered.groupby("user_id", sort=False)["item_id"].apply(list)
    sequences = [[] for _ in range(N_USERS)]
    for user, items in grouped.items():
        sequences[int(user)] = [int(item) + 1 for item in items]  # zero is padding
    return sequences


class SequenceDataset(Dataset):
    def __init__(self, sequences: list[list[int]], max_len: int, seed: int):
        self.sequences = sequences
        self.users = [u for u, seq in enumerate(sequences) if len(seq) >= 2]
        self.max_len = max_len
        self.seed = seed

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        seq = self.sequences[self.users[index]][-(self.max_len + 1) :]
        inp = np.zeros(self.max_len, dtype=np.int64)
        pos = np.zeros(self.max_len, dtype=np.int64)
        n = len(seq) - 1
        # Left-align valid tokens. Right alignment creates fully-masked causal
        # attention rows at the prefix; their NaNs can contaminate later layers.
        inp[:n] = seq[:-1]
        pos[:n] = seq[1:]
        rng = np.random.default_rng(self.seed + index)
        seen = set(seq)
        neg = rng.integers(1, N_ITEMS + 1, size=self.max_len, dtype=np.int64)
        valid = pos != 0
        for j in np.flatnonzero(valid):
            while int(neg[j]) in seen:
                neg[j] = rng.integers(1, N_ITEMS + 1)
        neg[~valid] = 0
        return inp, pos, neg


class SASRec(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.max_len = config.max_len
        self.item = nn.Embedding(N_ITEMS + 1, config.dim, padding_idx=0)
        self.position = nn.Embedding(config.max_len, config.dim)
        layer = nn.TransformerEncoderLayer(
            d_model=config.dim,
            nhead=config.heads,
            dim_feedforward=4 * config.dim,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, config.layers)
        self.dropout = nn.Dropout(config.dropout)
        self.norm = nn.LayerNorm(config.dim)
        nn.init.normal_(self.item.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def encode(self, sequence):
        positions = torch.arange(self.max_len, device=sequence.device)[None, :]
        x = self.dropout(self.item(sequence) + self.position(positions))
        causal = torch.triu(
            torch.ones(self.max_len, self.max_len, device=sequence.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.encoder(x, mask=causal, src_key_padding_mask=sequence.eq(0))
        return self.norm(x)

    def forward(self, sequence, positive, negative):
        hidden = self.encode(sequence)
        return (hidden * self.item(positive)).sum(-1), (hidden * self.item(negative)).sum(-1)


def padded_sequences(sequences, users, max_len):
    result = np.zeros((len(users), max_len), dtype=np.int64)
    lengths = np.zeros(len(users), dtype=np.int64)
    for row, user in enumerate(users):
        seq = sequences[int(user)][-max_len:]
        lengths[row] = len(seq)
        result[row, : len(seq)] = seq
    return result, lengths


def score_fn(model, sequences, device, max_len):
    def score(users):
        padded, lengths = padded_sequences(sequences, users, max_len)
        batch = torch.from_numpy(padded).long().to(device)
        last = torch.from_numpy(np.maximum(lengths - 1, 0)).long().to(device)
        with torch.no_grad():
            encoded = model.encode(batch)
            hidden = encoded[torch.arange(len(batch), device=device), last]
            scores = hidden @ model.item.weight[1:].T
        scores = scores.float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("SASRec produced non-finite scores")
        return scores
    return score


def evaluate(model, sequences, train_part, validation, config, device):
    model.eval()
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(
        score_fn(model, sequences, device, config.max_len), users, to_csr(train_part),
        batch=config.eval_batch,
    )
    return recall_at_k(recs, gt)


def fit(train_part, validation, config: Config, fixed_epochs=None):
    seed_everything(config.seed)
    device = choose_device(config.device)
    sequences = build_sequences(train_part)
    loader = DataLoader(
        SequenceDataset(sequences, config.max_len, config.seed),
        batch_size=config.batch_size, shuffle=True, num_workers=2, pin_memory=device.type == "cuda",
    )
    model = SASRec(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    epochs = fixed_epochs or config.epochs
    best_score, best_epoch, best_state, stale = -1.0, epochs, None, 0
    print(f"[device] {device}")
    print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")
    for epoch in range(1, epochs + 1):
        model.train(); total = count = 0; started = time.time()
        for inp, pos, neg in loader:
            inp, pos, neg = inp.to(device), pos.to(device), neg.to(device)
            optimizer.zero_grad(set_to_none=True)
            pos_logits, neg_logits = model(inp, pos, neg)
            valid = pos.ne(0)
            loss = (F.softplus(-pos_logits[valid]) + F.softplus(neg_logits[valid])).mean()
            loss.backward(); optimizer.step()
            total += float(loss) * int(valid.sum()); count += int(valid.sum())
        print(f"[epoch {epoch:03d}/{epochs}] loss={total/max(count,1):.4f} time={time.time()-started:.1f}s")
        if validation is not None and (epoch == 1 or epoch % config.eval_every == 0):
            result = evaluate(model, sequences, train_part, validation, config, device)
            print(f"[validation] epoch={epoch} Recall@20={result:.5f}")
            if result > best_score:
                best_score, best_epoch = result, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; stale = 0
            else:
                stale += 1
                if stale >= config.patience:
                    print("[early-stop]"); break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, sequences, device, best_epoch, best_score


def save_checkpoint(model, config, epoch, score, suffix):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{datetime.now():%m%d_%H%M%S}_zobbo0408_sasrec_{suffix}.pt"
    torch.save({"state_dict": model.state_dict(), "config": asdict(config), "epoch": epoch, "validation": score}, path)
    print(f"[checkpoint] {path}")
    return path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=64); p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--layers", type=int, default=2); p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=.2); p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5); p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=4); p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=SEED); p.add_argument("--split", choices=MODES, default="temporal")
    p.add_argument("--device", default="auto"); p.add_argument("--submit", action="store_true")
    p.add_argument("--no-submit", action="store_true")
    return p.parse_args()


def main():
    a = parse_args(); config = Config(**{k: v for k, v in vars(a).items() if k in Config.__dataclass_fields__})
    train = load_train(); train_part, validation = split_per_user(train, mode=config.split)
    print(f"[split] mode={config.split} train={len(train_part):,} validation={len(validation):,}")
    model, sequences, device, epoch, score = fit(train_part, validation, config)
    save_checkpoint(model, config, epoch, score, "validation")
    if a.submit:
        full_model, full_sequences, device, _, _ = fit(train, None, config, fixed_epochs=epoch)
        save_checkpoint(full_model, config, epoch, score, "full")
        users = load_test_users()
        recs = topk_batched(score_fn(full_model, full_sequences, device, config.max_len), users, to_csr(train), batch=config.eval_batch)
        path = save_submission(recs, users, "zobbo0408_sasrec", seen=user_item_sets(train)); print(f"[submission] {path}")


if __name__ == "__main__":
    main()
