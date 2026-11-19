"""ItemKNN + popularity hybrid for the Amazon Top-20 competition.

The model is intentionally classical and transparent:
1. learn item-item co-occurrence similarities from implicit interactions,
2. score candidates from each user's history,
3. add a small popularity prior,
4. remove seen items and return exactly 20 unseen products.

Run a local hyper-parameter sweep:
    python scripts/zobbo0408_hybrid.py --tune --no-submit

Train on all data and create a submission:
    python scripts/zobbo0408_hybrid.py --alpha 0.65 --pop-weight 0.4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_ITEMS  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def build_similarity(train_df, alpha: float) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Return binary user-item X and asymmetric-cosine item similarity S."""
    x = to_csr(train_df)
    cooc = (x.T @ x).tocsr()
    cooc.setdiag(0)
    cooc.eliminate_zeros()
    degree = np.asarray(x.sum(axis=0)).ravel().astype(np.float32) + 1e-6
    left = sp.diags(np.power(degree, -alpha, dtype=np.float32))
    right = sp.diags(np.power(degree, -(1.0 - alpha), dtype=np.float32))
    similarity = (left @ cooc @ right).astype(np.float32).tocsr()
    return x, similarity


def popularity_prior(train_df) -> np.ndarray:
    """Log popularity prior scaled to [0, 1]."""
    pop = np.bincount(train_df["item_id"], minlength=N_ITEMS).astype(np.float32)
    pop = np.log1p(pop)
    return pop / max(float(pop.max()), 1.0)


def hybrid_score_fn(
    profile: sp.csr_matrix,
    similarity: sp.csr_matrix,
    pop: np.ndarray,
    pop_weight: float,
):
    def score(users):
        scores = (profile[users] @ similarity).toarray().astype(np.float32, copy=False)
        scale = np.maximum(scores.max(axis=1, keepdims=True), 1e-8)
        scores /= scale
        scores += pop_weight * pop[None, :]
        return scores

    return score


def tune(train_df, split: str, eval_batch: int) -> tuple[float, float, float]:
    """Sweep a compact grid without recomputing item scores for each pop weight."""
    train_part, validation = split_per_user(train_df, mode=split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    seen = to_csr(train_part)
    pop = popularity_prior(train_part)
    denominator = sum(min(len(items), K) for items in gt.values())

    alphas = (0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
    pop_weights = (0.1, 0.2, 0.3, 0.4, 0.5)
    best = (-1.0, 0.5, 0.0)

    print(f"[split] mode={split} train={len(train_part):,} validation={len(validation):,}")
    for alpha in alphas:
        started = time.time()
        profile, similarity = build_similarity(train_part, alpha)
        hits = {weight: 0 for weight in pop_weights}
        for start in range(0, len(users), eval_batch):
            batch_users = users[start : start + eval_batch]
            base = (profile[batch_users] @ similarity).toarray().astype(np.float32, copy=False)
            base /= np.maximum(base.max(axis=1, keepdims=True), 1e-8)
            rows = seen[batch_users]
            row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
            for weight in pop_weights:
                scores = base + weight * pop[None, :]
                scores[row_index, rows.indices] = -np.inf
                top = np.argpartition(-scores, K, axis=1)[:, :K]
                for row, user_id in enumerate(batch_users):
                    hits[weight] += len(set(top[row].tolist()) & gt[int(user_id)])

        for weight in pop_weights:
            recall = hits[weight] / denominator
            print(f"[validation] alpha={alpha:.2f} pop_weight={weight:.2f} Recall@20={recall:.5f}")
            if recall > best[0]:
                best = (recall, alpha, weight)
        print(f"[alpha] {alpha:.2f} time={time.time() - started:.1f}s")

    print(f"[best] Recall@20={best[0]:.5f} alpha={best[1]:.2f} pop_weight={best[2]:.2f}")
    return best


def evaluate(train_df, alpha: float, pop_weight: float, split: str) -> float:
    train_part, validation = split_per_user(train_df, mode=split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, similarity = build_similarity(train_part, alpha)
    recs = topk_batched(
        hybrid_score_fn(profile, similarity, popularity_prior(train_part), pop_weight),
        users,
        profile,
    )
    score = recall_at_k(recs, gt)
    print(f"[validation] split={split} alpha={alpha:.2f} pop_weight={pop_weight:.2f} Recall@20={score:.5f}")
    return score


def create_submission(train_df, alpha: float, pop_weight: float) -> Path:
    test_users = load_test_users()
    profile, similarity = build_similarity(train_df, alpha)
    recs = topk_batched(
        hybrid_score_fn(profile, similarity, popularity_prior(train_df), pop_weight),
        test_users,
        profile,
    )
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_hybrid",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--split", choices=("random", "temporal"), default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    args = parser.parse_args()

    train_df = load_train()
    if args.tune:
        _, alpha, pop_weight = tune(train_df, args.split, args.eval_batch)
    else:
        alpha, pop_weight = args.alpha, args.pop_weight
        evaluate(train_df, alpha, pop_weight, args.split)

    if not args.no_submit:
        create_submission(train_df, alpha, pop_weight)


if __name__ == "__main__":
    main()
