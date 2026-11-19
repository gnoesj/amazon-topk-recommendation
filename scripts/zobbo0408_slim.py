"""SLIM ElasticNet item-item recommender.

SLIM trains one sparse positive ElasticNet model per target item.  It is much
slower than ItemKNN, but learns item-item weights rather than fixing a formula.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import ElasticNet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def train_slim(
    train_df,
    alpha: float,
    l1_ratio: float,
    topk: int,
    max_iter: int,
    tol: float,
    seed: int,
    target_limit: int = 0,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    profile = to_csr(train_df)
    matrix = profile.tocsc(copy=True)
    model = ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        positive=True,
        fit_intercept=False,
        copy_X=False,
        precompute=False,
        max_iter=max_iter,
        tol=tol,
        selection="random",
        random_state=seed,
    )
    rows, cols, values = [], [], []
    item_count = N_ITEMS if target_limit <= 0 else min(target_limit, N_ITEMS)
    started = time.time()

    for target in range(item_count):
        column_start, column_end = matrix.indptr[target], matrix.indptr[target + 1]
        saved = matrix.data[column_start:column_end].copy()
        target_values = matrix[:, target].toarray().ravel()
        matrix.data[column_start:column_end] = 0.0
        model.fit(matrix, target_values)
        matrix.data[column_start:column_end] = saved

        coefficients = model.coef_
        candidates = np.flatnonzero(coefficients > 0)
        if len(candidates) > topk:
            selected = np.argpartition(coefficients[candidates], -topk)[-topk:]
            candidates = candidates[selected]
        if len(candidates):
            order = np.argsort(-coefficients[candidates])
            candidates = candidates[order]
            rows.extend(candidates.tolist())
            cols.extend([target] * len(candidates))
            values.extend(coefficients[candidates].astype(np.float32).tolist())

        if (target + 1) % 500 == 0 or target + 1 == item_count:
            elapsed = time.time() - started
            rate = (target + 1) / max(elapsed, 1e-8)
            remaining = (item_count - target - 1) / max(rate, 1e-8)
            print(
                f"[slim] items={target + 1:,}/{item_count:,} "
                f"elapsed={elapsed / 60:.1f}m eta={remaining / 60:.1f}m"
            )

    similarity = sp.csr_matrix(
        (
            np.asarray(values, dtype=np.float32),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(N_ITEMS, N_ITEMS),
    )
    similarity.eliminate_zeros()
    print(f"[slim] similarity_nnz={similarity.nnz:,}")
    return profile, similarity


def save_similarity(similarity, name):
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    path = output_dir / f"{stamp}_zobbo0408_slim_{name}.npz"
    sp.save_npz(path, similarity)
    print(f"[similarity] {path}")
    return path


def score_fn(profile, similarity):
    return lambda users: (profile[users] @ similarity).toarray()


def evaluate(train_part, validation, args):
    profile, similarity = train_slim(
        train_part,
        args.alpha,
        args.l1_ratio,
        args.topk,
        args.max_iter,
        args.tol,
        args.seed,
        args.target_limit,
    )
    save_similarity(similarity, "validation")
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(score_fn(profile, similarity), users, profile)
    result = recall_at_k(recs, gt)
    print(
        f"[validation] alpha={args.alpha} l1_ratio={args.l1_ratio} "
        f"topk={args.topk} Recall@20={result:.5f}"
    )
    return result


def create_submission(train_df, args):
    profile, similarity = train_slim(
        train_df,
        args.alpha,
        args.l1_ratio,
        args.topk,
        args.max_iter,
        args.tol,
        args.seed,
    )
    save_similarity(similarity, "full")
    test_users = load_test_users()
    recs = topk_batched(score_fn(profile, similarity), test_users, profile)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_slim",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--l1-ratio", type=float, default=0.1)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--target-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.alpha <= 0 or not 0 <= args.l1_ratio <= 1 or args.topk < 1:
        raise ValueError("invalid SLIM hyperparameters")
    train_df = load_train()
    train_part, validation = split_per_user(train_df, mode=args.split)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    evaluate(train_part, validation, args)
    if not args.no_submit and args.target_limit <= 0:
        create_submission(train_df, args)


if __name__ == "__main__":
    main()
