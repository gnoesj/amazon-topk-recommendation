"""Candidate and feature extensions for Interacted Ranker v3."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]  # 저장소 루트 (src/)
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, N_ITEMS, N_USERS  # noqa: E402
from src.data import load_item_meta, load_reviews, to_csr  # noqa: E402
from review_models import (  # noqa: E402
    SimpleXConfig, fit_simplex, load_simplex, save_simplex,
)

WINDOWS = (1, 3, 5, 10, 30, 100)
REVIEW_FEATURES = (
    "rev_desc_sim", "rev_pos_sem", "rev_neg_sem", "rev_sem_margin",
    "rev_all_tfidf", "rev_pos_tfidf", "rev_neg_tfidf", "rev_tfidf_margin",
    "rev_verified_ratio", "rev_helpful_mean", "rev_pos_missing", "rev_neg_missing",
    "pref_store", "pref_leaf", "pref_cat2", "pref_price", "pref_rating",
    "item_verified_ratio", "item_helpful_mean",
)


def _pair_sparse(matrix: sp.csr_matrix, users, items, chunk=750_000):
    out = np.empty(len(users), np.float32)
    for start in range(0, len(users), chunk):
        end = min(start + chunk, len(users))
        out[start:end] = np.asarray(matrix[users[start:end], items[start:end]]).reshape(-1)
    return out


def _pair_dense(user_matrix, item_matrix, users, items, chunk=300_000):
    out = np.empty(len(users), np.float32)
    for start in range(0, len(users), chunk):
        end = min(start + chunk, len(users))
        out[start:end] = np.einsum(
            "ij,ij->i", user_matrix[users[start:end]], item_matrix[items[start:end]],
            optimize=True,
        )
    return out


def _pair_sparse_rows(user_matrix, item_matrix, users, items):
    """Sparse row cosine grouped by user to avoid duplicating large profiles."""
    out = np.zeros(len(users), np.float32)
    order = np.argsort(users, kind="stable")
    sorted_users = users[order]
    unique, first, counts = np.unique(
        sorted_users, return_index=True, return_counts=True
    )
    for index, (user, start, count) in enumerate(zip(unique, first, counts)):
        positions = order[start:start + count]
        profile = user_matrix.getrow(int(user))
        if profile.nnz:
            values = item_matrix[items[positions]].dot(profile.T)
            out[positions] = np.asarray(values.toarray()).reshape(-1).astype(np.float32)
        if index and index % 4000 == 0:
            print(f"[review-tfidf-pairs] users={index:,}/{len(unique):,}", flush=True)
    return out


def _review_documents(joined):
    def clean(v):
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    docs = [f"{clean(a)} {clean(a)} {clean(b)}" for a, b in zip(joined.title, joined.text)]
    grouped = pd.DataFrame({"item_id": joined.item_id, "doc": docs}).groupby("item_id").doc.agg(" ".join)
    meta = load_item_meta(["title", "description", "features"])
    result = [
        f"{clean(row.title)} {clean(row.title)} {clean(row.description)} {clean(row.features)}"
        for row in meta.itertuples(index=False)
    ]
    for item, doc in grouped.items(): result[int(item)] += " " + doc
    return result


def _weighted_ui(frame, weights):
    return sp.csr_matrix(
        (np.asarray(weights, np.float32), (frame.user_id.to_numpy(), frame.item_id.to_numpy())),
        shape=(N_USERS, N_ITEMS),
    )


def _normalized_dense_profile(ui, item_embedding):
    values = np.asarray(ui @ item_embedding, np.float32)
    return normalize(values).astype(np.float32)


def _codes(values):
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.number):
        values = np.nan_to_num(values, nan=-1).astype(np.int64)
        values -= values.min()
        return values.astype(np.int32)
    return pd.factorize(pd.Series(values).fillna(""), sort=True)[0].astype(np.int32)


class ReviewPreferencePack:
    """Fold-safe positive/negative semantic, TF-IDF and structured preferences."""
    def __init__(self, history: pd.DataFrame, metadata: dict, max_tfidf=30_000):
        reviews = load_reviews(["title", "text", "helpful_vote", "verified_purchase"])
        joined = history.merge(reviews, on=["user_id", "item_id"], how="left", validate="one_to_one")
        joined["helpful_vote"] = pd.to_numeric(joined.helpful_vote, errors="coerce").fillna(0).clip(lower=0)
        joined["verified_purchase"] = joined.verified_purchase.fillna(False).astype(np.float32)
        helpful = np.log1p(joined.helpful_vote.to_numpy(np.float32))
        verified = joined.verified_purchase.to_numpy(np.float32)
        rating = joined.rating.to_numpy(np.float32)
        confidence = (1 + .25 * verified) * (1 + .10 * helpful)
        positive = (rating >= 4).astype(np.float32) * (rating - 3) * confidence
        negative = (rating <= 2).astype(np.float32) * (3 - rating) * confidence
        all_weight = confidence * (.5 + rating / 10)

        semantic = normalize(np.asarray(metadata["st"], np.float32)).astype(np.float32)
        self.semantic = semantic
        self.sem_all = _normalized_dense_profile(_weighted_ui(joined, all_weight), semantic)
        self.sem_pos = _normalized_dense_profile(_weighted_ui(joined, positive), semantic)
        self.sem_neg = _normalized_dense_profile(_weighted_ui(joined, negative), semantic)

        documents = _review_documents(joined)
        vectorizer = TfidfVectorizer(
            max_features=max_tfidf, ngram_range=(1, 2), min_df=2, max_df=.995,
            sublinear_tf=True, strip_accents="unicode", dtype=np.float32, norm="l2",
        )
        self.item_tfidf = vectorizer.fit_transform(documents).astype(np.float32).tocsr()
        self.tfidf_all = normalize(_weighted_ui(joined, all_weight) @ self.item_tfidf).tocsr()
        self.tfidf_pos = normalize(_weighted_ui(joined, positive) @ self.item_tfidf).tocsr()
        self.tfidf_neg = normalize(_weighted_ui(joined, negative) @ self.item_tfidf).tocsr()

        counts = joined.groupby("user_id").size().reindex(range(N_USERS), fill_value=0).to_numpy(np.float32)
        self.hist_len = counts
        self.pos_missing = (np.bincount(joined.user_id, weights=(rating >= 4), minlength=N_USERS) == 0).astype(np.float32)
        self.neg_missing = (np.bincount(joined.user_id, weights=(rating <= 2), minlength=N_USERS) == 0).astype(np.float32)
        self.verified_ratio = np.bincount(joined.user_id, weights=verified, minlength=N_USERS) / np.maximum(counts, 1)
        self.helpful_mean = np.bincount(joined.user_id, weights=helpful, minlength=N_USERS) / np.maximum(counts, 1)
        item_count = np.bincount(joined.item_id, minlength=N_ITEMS).astype(np.float32)
        self.item_verified = np.bincount(joined.item_id, weights=verified, minlength=N_ITEMS) / np.maximum(item_count, 1)
        self.item_helpful = np.bincount(joined.item_id, weights=helpful, minlength=N_ITEMS) / np.maximum(item_count, 1)

        self.store, self.leaf, self.cat2 = (_codes(metadata[k]) for k in ("store", "leaf", "cat2"))
        binary = to_csr(history)
        self.pref = []
        entropy_terms = []
        for values in (self.store, self.leaf, self.cat2):
            onehot = sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), values)))
            raw = (binary @ onehot).tocsr()
            den = np.asarray(raw.sum(1)).ravel(); den[den == 0] = 1
            normalized = (sp.diags(1 / den) @ raw).tocsr(); self.pref.append(normalized)
            p = normalized.copy(); p.data = -(p.data * np.log(p.data + 1e-12))
            entropy_terms.append(np.asarray(p.sum(1)).ravel())
        entropy = np.mean(entropy_terms, axis=0).astype(np.float32)
        self.taste_narrow = (1 / (1 + entropy)).astype(np.float32)

        self.price = np.nan_to_num(np.asarray(metadata["price"], np.float32), nan=np.nanmedian(metadata["price"]))
        self.avg_rating = np.nan_to_num(np.asarray(metadata["avg_rating"], np.float32), nan=0)
        den = np.maximum(counts, 1)
        self.user_price = np.asarray(binary @ self.price).ravel() / den
        self.user_rating = np.asarray(binary @ self.avg_rating).ravel() / den
        del reviews, joined, binary

    def add(self, frame: pd.DataFrame):
        u = frame.user_id.to_numpy(np.int32); i = frame.item_id.to_numpy(np.int32)
        feature_values = {}
        feature_values["rev_all_sem"] = _pair_dense(self.sem_all, self.semantic, u, i)
        feature_values["rev_pos_sem"] = _pair_dense(self.sem_pos, self.semantic, u, i)
        feature_values["rev_neg_sem"] = _pair_dense(self.sem_neg, self.semantic, u, i)
        feature_values["rev_sem_margin"] = feature_values["rev_pos_sem"] - feature_values["rev_neg_sem"]
        feature_values["rev_all_tfidf"] = _pair_sparse_rows(self.tfidf_all, self.item_tfidf, u, i)
        feature_values["rev_desc_sim"] = feature_values["rev_all_tfidf"]
        feature_values["rev_pos_tfidf"] = _pair_sparse_rows(self.tfidf_pos, self.item_tfidf, u, i)
        feature_values["rev_neg_tfidf"] = _pair_sparse_rows(self.tfidf_neg, self.item_tfidf, u, i)
        feature_values["rev_tfidf_margin"] = feature_values["rev_pos_tfidf"] - feature_values["rev_neg_tfidf"]
        feature_values["rev_verified_ratio"] = self.verified_ratio[u]
        feature_values["rev_helpful_mean"] = self.helpful_mean[u]
        feature_values["rev_pos_missing"] = self.pos_missing[u]
        feature_values["rev_neg_missing"] = self.neg_missing[u]
        extra = {
            "pref_store": _pair_sparse(self.pref[0], u, self.store[i]),
            "pref_leaf": _pair_sparse(self.pref[1], u, self.leaf[i]),
            "pref_cat2": _pair_sparse(self.pref[2], u, self.cat2[i]),
            "pref_price": np.exp(-np.abs(np.log1p(self.price[i]) - np.log1p(self.user_price[u]))).astype(np.float32),
            "pref_rating": np.exp(-np.abs(self.avg_rating[i] - self.user_rating[u])).astype(np.float32),
            "item_verified_ratio": self.item_verified[i].astype(np.float32),
            "item_helpful_mean": self.item_helpful[i].astype(np.float32),
            "v3_hist_len": self.hist_len[u].astype(np.float32),
            "v3_taste_narrow": self.taste_narrow[u].astype(np.float32),
        }
        feature_values.update(extra)
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(feature_values)], axis=1)


def _load_order():
    order, seen = [], set()
    with open(DATA_DIR / "train_reviews.jsonl", encoding="utf-8") as file:
        for line in file:
            user = int(json.loads(line)["user_id"])
            if user not in seen: seen.add(user); order.append(user)
    order = np.asarray(order, np.int32)
    if len(order) != N_USERS: raise ValueError("Ordering artifact does not cover every user")
    rank = np.empty(N_USERS, np.int32); rank[order] = np.arange(N_USERS)
    return order, rank


def _direction_matrix(order, window, previous, scale=None):
    rank = np.arange(N_USERS); rows=[]; cols=[]; data=[]
    scale = scale or max(window / 3, 1)
    for distance in range(1, window + 1):
        target = rank - distance if previous else rank + distance
        valid = (target >= 0) & (target < N_USERS)
        rows.append(order[rank[valid]]); cols.append(order[target[valid]])
        data.append(np.full(valid.sum(), np.exp(-distance / scale), np.float32))
    matrix = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(N_USERS, N_USERS))
    den = np.asarray(matrix.sum(1)).ravel(); den[den == 0] = 1
    return (sp.diags(1 / den) @ matrix).tocsr()


class OrderingPack:
    def __init__(self, history):
        self.X = to_csr(history); self.order, self.rank = _load_order()
        near = _direction_matrix(self.order, 10, True) + _direction_matrix(self.order, 10, False)
        near = (sp.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1e-8)) @ near).tocsr()
        neighbor_items = (near @ self.X).tocsr()
        self.common = np.asarray(self.X.multiply(neighbor_items).sum(1)).ravel().astype(np.float32)
        del near, neighbor_items

    def add(self, frame):
        u = frame.user_id.to_numpy(np.int32); i = frame.item_id.to_numpy(np.int32)
        chunk_users, local_u = np.unique(u, return_inverse=True)
        features = {}
        repeated = np.zeros(len(frame), np.float32)
        for window in WINDOWS:
            for label, previous in (("prev", True), ("next", False)):
                # Only materialize scores for this user chunk.  Creating scores for all
                # 36k users was the main peak-memory source in the original v3 run.
                neighbors = _direction_matrix(self.order, window, previous)[chunk_users]
                scores = (neighbors @ self.X).tocsr()
                column = f"ord_{label}_w{window}"
                features[column] = _pair_sparse(scores, local_u, i)
                repeated += (features[column] > 0)
                del neighbors, scores; gc.collect()
        compact = pd.DataFrame({"user_id": u, **features})
        grouped = compact.groupby("user_id", sort=False)
        sizes = grouped["user_id"].transform("size").to_numpy(np.float32)
        for column in tuple(features):
            features[f"r_{column}"] = (
                grouped[column].rank(ascending=False, method="average").to_numpy(np.float32)
                / np.maximum(sizes, 1)
            )
        features["ord_repeat_windows"] = repeated
        features["ord_near_common"] = self.common[u]
        del compact
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(features)], axis=1)


def register_candidate_sources(FT):
    additions = [
        ("freedom_50", "s_freedom", 50, False),
        ("simplex_50", "s_simplex", 50, False),
    ]
    names = {row[0] for row in FT.SOURCES}
    for row in additions:
        if row[0] not in names: FT.SOURCES.append(row)
    FT.BIT.clear(); FT.BIT.update({name: 1 << j for j, (name, *_) in enumerate(FT.SOURCES)})


class EnhancedFeatureBuilderMixin:
    """Mixin placed before FeatureBuilderV3 in the MRO."""
    def configure_v3(self, freedom_state, simplex_bundle):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.v3_device = device
        self.fr_u = freedom_state["U"].float().to(device)
        self.fr_i = freedom_state["I"].float().to(device)
        self.simplex, self.sx_hist, self.sx_len = simplex_bundle
        return self

    def _scores(self, ub, Xb):
        scores = super()._scores(ub, Xb)
        with torch.inference_mode():
            ids = torch.as_tensor(ub, dtype=torch.long, device=self.v3_device)
            scores["s_freedom"] = (self.fr_u[ids] @ self.fr_i.T).float().cpu().numpy()
        scores["s_simplex"] = self.simplex.score(ub, self.sx_hist, self.sx_len)
        return scores

    def build(self, users, batch=512):
        frame = super().build(users, batch=batch)
        grouped = frame.groupby("user_id", sort=False)
        size = grouped.item_id.transform("size").to_numpy(np.float32)
        for column in ("s_freedom", "s_simplex"):
            frame[f"r_{column[2:]}"] = grouped[column].rank(ascending=False, method="first").to_numpy(np.float32)
            frame[f"z_{column[2:]}"] = frame[column].to_numpy(np.float32) / (grouped[column].transform("max").abs().to_numpy(np.float32) + 1e-9)
            frame[f"pct_{column[2:]}"] = frame[f"r_{column[2:]}"] / np.maximum(size, 1)
        frame["src_freedom"] = ((frame.src.to_numpy(np.uint32) & np.uint32(1 << [x[0] for x in self.SOURCES_REF].index("freedom_50"))) != 0).astype(np.float32)
        frame["src_simplex"] = ((frame.src.to_numpy(np.uint32) & np.uint32(1 << [x[0] for x in self.SOURCES_REF].index("simplex_50"))) != 0).astype(np.float32)
        return frame


def make_builder_class(FT):
    register_candidate_sources(FT)
    class EnhancedBuilder(EnhancedFeatureBuilderMixin, FT.FeatureBuilderV3):
        SOURCES_REF = FT.SOURCES
    return EnhancedBuilder


def ensure_simplex(path: Path, history, cfg: SimpleXConfig, device):
    if path.exists(): return load_simplex(path, N_USERS, N_ITEMS, device)[:3]
    model, h, n = fit_simplex(history, N_USERS, N_ITEMS, cfg, device)
    save_simplex(path, model, h, n, cfg)
    return model, h, n

