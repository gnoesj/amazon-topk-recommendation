"""Ordering + LightGCN v1 + TF-IDF + BM25 ItemKNN ensemble."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_bm25_itemknn import bm25_weight_item_user  # noqa: E402
from zobbo0408_content_tfidf import build_content_model, build_item_features  # noqa: E402
from zobbo0408_ensemble import (  # noqa: E402
    build_components,
    lightgcn_scores,
    load_lightgcn,
    minmax_rows,
)
from zobbo0408_lightgcn import choose_device  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_rp3beta import keep_topk  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


def build_base_models(train_df, order, checkpoint_path, item_features, args, device):
    profile, ordering_fn = build_components(
        train_df,
        order,
        args.order_alpha,
        args.pop_weight,
        args.window,
        args.decay,
        args.artifact_weight,
        args.previous_share,
    )
    user_vectors, item_vectors, _ = load_lightgcn(checkpoint_path, train_df, device)
    _, raw_content_fn = build_content_model(train_df, item_features)

    def base_fn(users):
        light = lightgcn_scores(users, user_vectors, item_vectors)
        content = minmax_rows(raw_content_fn(users).astype(np.float32))
        return (
            ordering_fn(users)
            + args.lightgcn_weight * light
            + args.content_weight * content
        )

    return profile, base_fn


def build_bm25_similarities(train_df, k1, b, topks):
    profile = to_csr(train_df)
    weighted = bm25_weight_item_user(profile, k1, b)
    full_similarity = (weighted @ weighted.T).astype(np.float32).tocsr()
    full_similarity.setdiag(0)
    full_similarity.eliminate_zeros()
    print(f"[bm25] full_similarity_nnz={full_similarity.nnz:,}")
    similarities = {topk: keep_topk(full_similarity, topk) for topk in topks}
    return profile, similarities


def bm25_scores(profile, similarity, users):
    scores = (profile[users] @ similarity).toarray().astype(np.float32)
    return minmax_rows(scores)


def tune(train_df, order, checkpoint_path, item_features, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    denominator = sum(min(len(items), K) for items in gt.values())
    profile, base_fn = build_base_models(
        train_part, order, checkpoint_path, item_features, args, device
    )
    topks = (3000, 5000, 19546)
    weights = (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4)
    bm_profile, similarities = build_bm25_similarities(
        train_part, args.bm25_k1, args.bm25_b, topks
    )
    combinations = [(topk, weight) for topk in topks for weight in weights]
    hits = {pair: 0 for pair in combinations}
    started = time.time()

    for start in range(0, len(users), args.eval_batch):
        batch_users = users[start : start + args.eval_batch]
        base = base_fn(batch_users)
        bm25_by_topk = {
            topk: bm25_scores(bm_profile, similarities[topk], batch_users)
            for topk in topks
        }
        rows = profile[batch_users]
        row_index = np.repeat(np.arange(len(batch_users)), np.diff(rows.indptr))
        for topk, weight in combinations:
            scores = base + weight * bm25_by_topk[topk]
            scores[row_index, rows.indices] = -np.inf
            top = np.argpartition(-scores, K, axis=1)[:, :K]
            for row, user_id in enumerate(batch_users):
                hits[(topk, weight)] += len(set(top[row].tolist()) & gt[int(user_id)])

    best = (-1.0, 5000, 0.0)
    for topk, weight in combinations:
        recall = hits[(topk, weight)] / denominator
        print(
            f"[validation] bm25_topk={topk} bm25_weight={weight:.2f} "
            f"Recall@20={recall:.5f}"
        )
        if recall > best[0]:
            best = (recall, topk, weight)
    print(
        f"[best] Recall@20={best[0]:.5f} bm25_topk={best[1]} "
        f"bm25_weight={best[2]:.2f} time={time.time() - started:.1f}s"
    )
    return best


def evaluate(train_df, order, checkpoint_path, item_features, args, device):
    train_part, validation = split_per_user(train_df, mode=args.split)
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    profile, base_fn = build_base_models(
        train_part, order, checkpoint_path, item_features, args, device
    )
    bm_profile, similarities = build_bm25_similarities(
        train_part, args.bm25_k1, args.bm25_b, (args.bm25_topk,)
    )
    similarity = similarities[args.bm25_topk]

    def combined(batch_users):
        return base_fn(batch_users) + args.bm25_weight * bm25_scores(
            bm_profile, similarity, batch_users
        )

    recs = topk_batched(combined, users, profile, batch=args.eval_batch)
    result = recall_at_k(recs, gt)
    print(f"[validation] BM25 ensemble Recall@20={result:.5f}")
    return result


def create_submission(train_df, order, checkpoint_path, item_features, args, device):
    profile, base_fn = build_base_models(
        train_df, order, checkpoint_path, item_features, args, device
    )
    bm_profile, similarities = build_bm25_similarities(
        train_df, args.bm25_k1, args.bm25_b, (args.bm25_topk,)
    )
    similarity = similarities[args.bm25_topk]

    def combined(batch_users):
        return base_fn(batch_users) + args.bm25_weight * bm25_scores(
            bm_profile, similarity, batch_users
        )

    test_users = load_test_users()
    recs = topk_batched(combined, test_users, profile, batch=args.eval_batch)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_bm25_ensemble",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lightgcn-weight", type=float, default=0.35)
    parser.add_argument("--content-weight", type=float, default=0.6)
    parser.add_argument("--bm25-weight", type=float, default=0.1)
    parser.add_argument("--bm25-k1", type=float, default=1.0)
    parser.add_argument("--bm25-b", type=float, default=0.1)
    parser.add_argument("--bm25-topk", type=int, default=5000)
    parser.add_argument("--max-features", type=int, default=60_000)
    parser.add_argument("--ngram-max", type=int, choices=(1, 2), default=2)
    parser.add_argument("--order-alpha", type=float, default=0.65)
    parser.add_argument("--pop-weight", type=float, default=0.4)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--artifact-weight", type=float, default=0.4)
    parser.add_argument("--previous-share", type=float, default=0.5)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.tune and args.submit:
        raise ValueError("--tune and --submit cannot be used together")
    device = choose_device(args.device)
    checkpoint_path = args.checkpoint or find_v1_checkpoint(submit=args.submit)
    train_df = load_train()
    order = load_user_order()
    item_features = build_item_features(args.max_features, args.ngram_max)
    if args.tune:
        _, bm25_topk, bm25_weight = tune(
            train_df, order, checkpoint_path, item_features, args, device
        )
        args.bm25_topk = bm25_topk
        args.bm25_weight = bm25_weight
    elif args.submit:
        if "_full.pt" not in checkpoint_path.name:
            raise ValueError("submission requires a full-data LightGCN v1 checkpoint")
        create_submission(train_df, order, checkpoint_path, item_features, args, device)
    else:
        evaluate(train_df, order, checkpoint_path, item_features, args, device)


if __name__ == "__main__":
    main()
