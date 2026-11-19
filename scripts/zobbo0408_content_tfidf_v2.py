"""Field-aware hybrid word/character TF-IDF content recommender."""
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

from src.config import N_ITEMS  # noqa: E402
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


PRESETS = {
    "balanced": (1.50, 0.75, 1.50, 0.80, 0.50),
    "structured": (1.25, 0.50, 2.00, 1.00, 0.35),
    "title": (2.00, 1.00, 1.00, 0.50, 0.30),
    "body": (1.20, 0.50, 1.20, 0.60, 1.00),
}


def text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if isinstance(value, dict):
        return " ".join(
            f"{text(key)} {text(item)}" for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return " ".join(text(part) for part in value)
    return str(value)


def vectorize(name, documents, **kwargs):
    started = time.time()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
        **kwargs,
    )
    matrix = vectorizer.fit_transform(documents).astype(np.float32).tocsr()
    print(
        f"[field] name={name} features={matrix.shape[1]:,} "
        f"nnz={matrix.nnz:,} time={time.time()-started:.1f}s"
    )
    return matrix


def build_blocks():
    columns = [
        "item_id", "title", "main_category", "categories", "store",
        "features", "description", "details",
    ]
    meta = load_item_meta(columns).sort_values("item_id")
    if len(meta) != N_ITEMS or not np.array_equal(
        meta["item_id"].to_numpy(), np.arange(N_ITEMS)
    ):
        raise ValueError("item_meta must contain every item_id exactly once")
    titles, categories, stores, bodies = [], [], [], []
    for row in meta.itertuples(index=False):
        titles.append(text(row.title))
        categories.append(
            f"{text(row.main_category)} {text(row.categories)}"
        )
        stores.append(text(row.store))
        bodies.append(
            f"{text(row.features)} {text(row.description)} {text(row.details)}"
        )
    return (
        vectorize(
            "title_word", titles, analyzer="word", ngram_range=(1, 2),
            max_df=0.98, max_features=30_000,
        ),
        vectorize(
            "title_char", titles, analyzer="char_wb", ngram_range=(3, 5),
            max_df=0.995, max_features=30_000,
        ),
        vectorize(
            "category", categories, analyzer="word", ngram_range=(1, 2),
            max_df=0.995, max_features=20_000,
        ),
        vectorize(
            "store", stores, analyzer="char_wb", ngram_range=(3, 5),
            max_df=0.995, max_features=10_000,
        ),
        vectorize(
            "body", bodies, analyzer="word", ngram_range=(1, 2),
            max_df=0.98, max_features=40_000,
        ),
    )


def combine_blocks(blocks, weights):
    weighted = [block * np.float32(weight) for block, weight in zip(blocks, weights)]
    features = sp.hstack(weighted, format="csr", dtype=np.float32)
    return normalize(features, norm="l2", axis=1, copy=False).tocsr()


def build_content_model(train_df, item_features):
    interaction = to_csr(train_df)
    profiles = (interaction @ item_features).astype(np.float32).tocsr()
    profiles = normalize(profiles, norm="l2", axis=1, copy=False).tocsr()

    def score(users):
        return (profiles[users] @ item_features.T).toarray()

    return interaction, score


def evaluate(train_part, validation, item_features, preset):
    gt = gt_from_df(validation)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    interaction, score = build_content_model(train_part, item_features)
    recommendations = topk_batched(score, users, interaction)
    result = recall_at_k(recommendations, gt)
    print(f"[validation] preset={preset} Content-TFIDF-v2 Recall@20={result:.5f}")
    return result


def create_submission(train_df, item_features, preset):
    interaction, score = build_content_model(train_df, item_features)
    users = load_test_users()
    recommendations = topk_batched(score, users, interaction)
    path = save_submission(
        recommendations,
        users,
        f"zobbo0408_content_tfidf_v2_{preset}",
        seen=user_item_sets(train_df),
    )
    print(f"[submission] {path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    train = load_train()
    train_part, validation = split_per_user(train, mode=args.split)
    print(
        f"[split] mode={args.split} train={len(train_part):,} "
        f"validation={len(validation):,}"
    )
    blocks = build_blocks()
    presets = PRESETS if args.tune else {args.preset: PRESETS[args.preset]}
    best = (-1.0, None, None)
    for preset, weights in presets.items():
        features = combine_blocks(blocks, weights)
        result = evaluate(train_part, validation, features, preset)
        if result > best[0]:
            best = (result, preset, features)
    print(f"[best] Recall@20={best[0]:.5f} preset={best[1]}")
    if not args.no_submit:
        create_submission(train, best[2], best[1])


if __name__ == "__main__":
    main()
