"""Metadata TF-IDF content-based recommender.

Uses only competition-provided title, category, store, and feature text.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    load_item_meta,
    load_test_users,
    load_train,
    to_csr,
    user_item_sets,
)
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if isinstance(value, list):
        return " ".join(text(part) for part in value)
    return str(value)


def build_item_features(max_features: int, ngram_max: int) -> sp.csr_matrix:
    meta = load_item_meta(
        ["item_id", "title", "main_category", "categories", "store", "features"]
    )
    documents = []
    for row in meta.itertuples(index=False):
        title = text(row.title)
        category = f"{text(row.main_category)} {text(row.categories)}"
        store = text(row.store)
        features = text(row.features)
        # Repeat structured fields so noisy feature text does not dominate them.
        documents.append(
            f"{title} {title} {category} {category} {store} {store} {features}"
        )
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, ngram_max),
        min_df=2,
        max_df=0.98,
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    started = time.time()
    item_features = vectorizer.fit_transform(documents).astype(np.float32).tocsr()
    print(
        f"[tfidf] items={item_features.shape[0]:,} features={item_features.shape[1]:,} "
        f"nnz={item_features.nnz:,} time={time.time() - started:.1f}s"
    )
    return item_features


def build_content_model(train_df, item_features):
    interaction = to_csr(train_df)
    user_profiles = (interaction @ item_features).astype(np.float32).tocsr()
    user_profiles = normalize(user_profiles, norm="l2", axis=1, copy=False).tocsr()

    def score(users):
        return (user_profiles[users] @ item_features.T).toarray()

    return interaction, score


def evaluate(train_part, validation, item_features):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    interaction, score = build_content_model(train_part, item_features)
    recs = topk_batched(score, users, interaction)
    result = recall_at_k(recs, gt)
    print(f"[validation] Content-TFIDF Recall@20={result:.5f}")
    return result


def create_submission(train_df, item_features):
    interaction, score = build_content_model(train_df, item_features)
    test_users = load_test_users()
    recs = topk_batched(score, test_users, interaction)
    path = save_submission(
        recs,
        test_users,
        "zobbo0408_content_tfidf",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-features", type=int, default=60_000)
    parser.add_argument("--ngram-max", type=int, choices=(1, 2), default=2)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_features < 1:
        raise ValueError("max-features must be positive")
    train_df = load_train()
    train_part, validation = split_per_user(train_df, mode=args.split)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    item_features = build_item_features(args.max_features, args.ngram_max)
    evaluate(train_part, validation, item_features)
    if not args.no_submit:
        create_submission(train_df, item_features)


if __name__ == "__main__":
    main()
