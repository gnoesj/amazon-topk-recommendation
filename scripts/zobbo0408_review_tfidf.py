"""Review-language content recommender; joins reviews by (user_id, item_id)."""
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

from src.data import load_reviews, load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def clean(value) -> str:
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def attach_reviews(train_df, reviews):
    return train_df.merge(reviews, on=["user_id", "item_id"], how="left", validate="one_to_one")


def build_review_features(train_df, reviews, max_features, analyzer, ngram_max):
    joined = attach_reviews(train_df, reviews)
    joined["document"] = [
        f"{clean(title)} {clean(title)} {clean(body)}"
        for title, body in zip(joined["title"], joined["text"])
    ]
    item_docs = joined.groupby("item_id", sort=False)["document"].agg(" ".join)
    documents = [""] * int(train_df["item_id"].max() + 1)
    from src.config import N_ITEMS
    documents = [""] * N_ITEMS
    for item, doc in item_docs.items():
        documents[int(item)] = doc
    ngram = (1, ngram_max) if analyzer == "word" else (3, ngram_max)
    vectorizer = TfidfVectorizer(
        analyzer=analyzer, ngram_range=ngram, min_df=2, max_df=.995,
        max_features=max_features, sublinear_tf=True, strip_accents="unicode",
        dtype=np.float32, norm="l2",
    )
    started = time.time()
    features = vectorizer.fit_transform(documents).astype(np.float32).tocsr()
    print(f"[review-tfidf] items={features.shape[0]:,} features={features.shape[1]:,} nnz={features.nnz:,} time={time.time()-started:.1f}s")
    return features, joined


def build_model(train_df, reviews, max_features, analyzer, ngram_max):
    features, joined = build_review_features(train_df, reviews, max_features, analyzer, ngram_max)
    verified = joined["verified_purchase"].fillna(False).astype(bool).to_numpy(np.float32)
    helpful = np.log1p(joined["helpful_vote"].fillna(0).to_numpy(np.float32))
    rating = joined["rating"].to_numpy(np.float32) / 5.0
    weights = (1.0 + .25 * verified + .10 * helpful) * (.5 + .5 * rating)
    interaction = to_csr(train_df, values=weights)
    profiles = normalize(interaction @ features, axis=1, norm="l2", copy=False).tocsr()
    def score(users):
        return (profiles[users] @ features.T).toarray()
    return to_csr(train_df), score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-features", type=int, default=100_000)
    p.add_argument("--analyzer", choices=("word", "char_wb"), default="word")
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--split", choices=MODES, default="random")
    p.add_argument("--eval-batch", type=int, default=512)
    p.add_argument("--submit", action="store_true"); p.add_argument("--no-submit", action="store_true")
    return p.parse_args()


def main():
    args = parse_args(); train = load_train()
    reviews = load_reviews(["title", "text", "helpful_vote", "verified_purchase"])
    train_part, validation = split_per_user(train, mode=args.split)
    print(f"[split] mode={args.split} train={len(train_part):,} validation={len(validation):,}")
    seen, score = build_model(train_part, reviews, args.max_features, args.analyzer, args.ngram_max)
    gt = gt_from_df(validation); users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(score, users, seen, batch=args.eval_batch)
    result = recall_at_k(recs, gt); print(f"[validation] Review-TFIDF Recall@20={result:.5f}")
    if args.submit:
        seen, score = build_model(train, reviews, args.max_features, args.analyzer, args.ngram_max)
        users = load_test_users(); recs = topk_batched(score, users, seen, batch=args.eval_batch)
        path = save_submission(recs, users, "zobbo0408_review_tfidf", seen=user_item_sets(train)); print(f"[submission] {path}")


if __name__ == "__main__":
    main()
