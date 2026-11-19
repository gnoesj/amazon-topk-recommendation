"""Best current ensemble plus MultVAE score."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from zobbo0408_als_ensemble import build_models as build_als_models  # noqa: E402
from zobbo0408_content_tfidf import build_item_features  # noqa: E402
from zobbo0408_ensemble import minmax_rows  # noqa: E402
from zobbo0408_lightgcn import choose_device  # noqa: E402
from zobbo0408_multvae import MultVAE  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


def find_multvae_checkpoint() -> Path:
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    candidates = list(output_dir.glob("*_zobbo0408_multvae_validation.pt"))
    if not candidates:
        raise FileNotFoundError("MultVAE validation checkpoint not found")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_multvae(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    model = MultVAE(
        int(config["hidden"]), int(config["latent"]), float(config["dropout"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(
        f"[multvae] checkpoint={checkpoint_path} epoch={checkpoint.get('epoch')} "
        f"validation={checkpoint.get('recall_at_20')}"
    )
    return model


def tune(train_df, order, light_checkpoint, vae_checkpoint, item_features, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, base_fn, als_fn = build_als_models(
        train_part, order, light_checkpoint, item_features, args, device
    )
    vae = load_multvae(vae_checkpoint, device)

    def vae_fn(batch_users):
        x = torch.from_numpy(profile[batch_users].toarray()).float().to(device)
        with torch.no_grad():
            logits, _, _ = vae(x, sample=False)
        return minmax_rows(logits.float().cpu().numpy())

    weights = (0.0, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4)
    hits = {weight: 0 for weight in weights}
    started = time.time()
    for start in range(0, len(users), args.eval_batch):
        batch_users = users[start : start + args.eval_batch]
        base = base_fn(batch_users) + args.als_weight * als_fn(batch_users)
        vae_scores = vae_fn(batch_users)
        rows = profile[batch_users]
        row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
        for weight in weights:
            scores = base + weight * vae_scores
            scores[row_index, rows.indices] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            for row, user_id in enumerate(batch_users):
                hits[weight] += len(set(top[row].tolist()) & gt[int(user_id)])

    best = (-1.0, 0.0)
    for weight in weights:
        recall = hits[weight] / denominator
        print(f"[validation] multvae_weight={weight:.2f} Recall@20={recall:.5f}")
        if recall > best[0]:
            best = (recall, weight)
    print(
        f"[best] Recall@20={best[0]:.5f} multvae_weight={best[1]:.2f} "
        f"time={time.time() - started:.1f}s"
    )
    return best


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--light-checkpoint", type=Path)
    parser.add_argument("--multvae-checkpoint", type=Path)
    parser.add_argument("--lightgcn-weight", type=float, default=0.35)
    parser.add_argument("--content-weight", type=float, default=0.6)
    parser.add_argument("--als-weight", type=float, default=0.15)
    parser.add_argument("--als-factors", type=int, default=32)
    parser.add_argument("--als-regularization", type=float, default=0.01)
    parser.add_argument("--als-iterations", type=int, default=30)
    parser.add_argument("--als-confidence", type=float, default=20.0)
    parser.add_argument("--max-features", type=int, default=60_000)
    parser.add_argument("--ngram-max", type=int, choices=(1, 2), default=2)
    parser.add_argument("--order-alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--artifact-weight", type=float, default=0.4)
    parser.add_argument("--previous-share", type=float, default=0.5)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--eval-batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.tune:
        raise ValueError("this validation script currently requires --tune")
    device = choose_device(args.device)
    light_checkpoint = args.light_checkpoint or find_v1_checkpoint(submit=False)
    vae_checkpoint = args.multvae_checkpoint or find_multvae_checkpoint()
    train_df = load_train()
    order = load_user_order()
    item_features = build_item_features(args.max_features, args.ngram_max)
    tune(
        train_df,
        order,
        light_checkpoint,
        vae_checkpoint,
        item_features,
        args,
        device,
    )


if __name__ == "__main__":
    main()
