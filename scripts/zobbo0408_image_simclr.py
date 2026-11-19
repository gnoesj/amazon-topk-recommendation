"""Image recommender with a small SimCLR encoder trained from scratch.

Only image URLs included in item_meta.jsonl are downloaded; no external dataset
or pretrained weight is used.
"""
from __future__ import annotations

import argparse
import io
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_item_meta, load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402


def main_image_url(images):
    if not isinstance(images, list):
        return None
    preferred = [x for x in images if isinstance(x, dict) and x.get("variant") == "MAIN"]
    for entry in preferred + images:
        if isinstance(entry, dict):
            for key in ("large", "hi_res", "thumb"):
                if entry.get(key):
                    return entry[key]
    return None


def download_one(task):
    item_id, url, image_dir, timeout = task
    path = image_dir / f"{item_id}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return True
    if not url:
        return False
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read(8_000_000)
        image = Image.open(io.BytesIO(data)).convert("RGB")
        image.thumbnail((512, 512)); image.save(path, format="JPEG", quality=90)
        return True
    except Exception:
        return False


def prepare_images(image_dir, workers, timeout):
    image_dir.mkdir(parents=True, exist_ok=True)
    meta = load_item_meta(["item_id", "images"])
    tasks = [(int(r.item_id), main_image_url(r.images), image_dir, timeout) for r in meta.itertuples(index=False)]
    success = 0; started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            success += int(future.result())
            if index % 1000 == 0:
                print(f"[download] {index:,}/{len(tasks):,} success={success:,}")
    print(f"[download] complete success={success:,}/{len(tasks):,} time={time.time()-started:.1f}s")


class ImageDataset(Dataset):
    def __init__(self, image_dir, train=True):
        self.items = [i for i in range(N_ITEMS) if (image_dir / f"{i}.jpg").exists()]
        self.image_dir = image_dir
        base = [transforms.Resize((128, 128))]
        if train:
            base += [transforms.RandomResizedCrop(112, scale=(.65, 1.0)), transforms.RandomHorizontalFlip(),
                     transforms.ColorJitter(.25, .25, .25, .08), transforms.RandomGrayscale(.1)]
        else:
            base += [transforms.CenterCrop(112)]
        base += [transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)]
        self.transform = transforms.Compose(base)
        self.train = train

    def __len__(self): return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = Image.open(self.image_dir / f"{item}.jpg").convert("RGB")
        if self.train:
            return self.transform(image), self.transform(image)
        return item, self.transform(image)


class VisualEncoder(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        channels = (3, 32, 64, 128, 256)
        blocks = []
        for left, right in zip(channels[:-1], channels[1:]):
            blocks += [nn.Conv2d(left, right, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(right), nn.GELU()]
        self.backbone = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1))
        self.projector = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, dim))

    def forward(self, x, project=True):
        feature = self.backbone(x).flatten(1)
        return F.normalize(self.projector(feature) if project else feature, dim=1)


def contrastive_loss(z1, z2, temperature):
    z = torch.cat((z1, z2), dim=0)
    similarity = z @ z.T / temperature
    similarity.fill_diagonal_(-torch.inf)
    n = len(z1); targets = (torch.arange(2*n, device=z.device) + n) % (2*n)
    return F.cross_entropy(similarity, targets)


def train_encoder(image_dir, args, device):
    dataset = ImageDataset(image_dir, train=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=device.type == "cuda", drop_last=True)
    model = VisualEncoder(args.dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for epoch in range(1, args.epochs + 1):
        model.train(); total = count = 0; started = time.time()
        for first, second in loader:
            first, second = first.to(device), second.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = contrastive_loss(model(first), model(second), args.temperature)
            loss.backward(); optimizer.step(); total += float(loss) * len(first); count += len(first)
        print(f"[epoch {epoch:03d}/{args.epochs}] loss={total/max(count,1):.4f} time={time.time()-started:.1f}s")
    return model


def extract_embeddings(model, image_dir, args, device):
    dataset = ImageDataset(image_dir, train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    embeddings = np.zeros((N_ITEMS, 256), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for items, images in loader:
            embeddings[items.numpy()] = model(images.to(device), project=False).cpu().numpy()
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True); embeddings /= np.maximum(norms, 1e-8)
    return embeddings


def build_score(train_df, embeddings):
    interaction = to_csr(train_df)
    profiles = interaction @ embeddings
    profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-8)
    def score(users): return profiles[users] @ embeddings.T
    return interaction, score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", type=Path, default=OUTPUT_DIR / "zobbo0408_item_images")
    p.add_argument("--workers", type=int, default=8); p.add_argument("--timeout", type=int, default=15)
    p.add_argument("--dim", type=int, default=128); p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=.15); p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--split", choices=MODES, default="random"); p.add_argument("--device", default="auto")
    p.add_argument("--skip-download", action="store_true"); p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--submit", action="store_true"); p.add_argument("--no-submit", action="store_true")
    return p.parse_args()


def main():
    args = parse_args(); seed_everything(args.seed); device = choose_device(args.device)
    if not args.skip_download: prepare_images(args.image_dir, args.workers, args.timeout)
    if args.prepare_only: return
    model = train_encoder(args.image_dir, args, device); embeddings = extract_embeddings(model, args.image_dir, args, device)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUTPUT_DIR / "zobbo0408_image_simclr.pt")
    np.save(OUTPUT_DIR / "zobbo0408_image_embeddings.npy", embeddings)
    train = load_train(); train_part, validation = split_per_user(train, mode=args.split)
    seen, score = build_score(train_part, embeddings); gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32); recs = topk_batched(score, users, seen)
    result = recall_at_k(recs, gt); print(f"[validation] Image-SimCLR Recall@20={result:.5f}")
    if args.submit:
        seen, score = build_score(train, embeddings); users = load_test_users(); recs = topk_batched(score, users, seen)
        path = save_submission(recs, users, "zobbo0408_image_simclr", seen=user_item_sets(train)); print(f"[submission] {path}")


if __name__ == "__main__":
    main()
