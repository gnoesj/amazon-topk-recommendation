"""Integrated Ranker built on the team's validated multi-fold pipeline.

The script keeps the proven candidate -> feature -> ranker structure and adds
only competition-provided information:

* The validated multi-source candidate pool is retained without reintroducing
  ablation-negative ranking features.
* Confidence-weighted interaction statistics use rating, recency,
  verified_purchase and helpful_vote.
* Full item metadata (title/category/store/features/description/details), image
  embeddings and multi-scale file-order neighbours become ranking features.
* XGBoost, CatBoost and MLP predictions use the locally validated fixed blend;
  the adaptive stacker is deliberately not used.

No external dataset is downloaded or read by this file.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import (  # noqa: E402
    load_item_meta,
    load_reviews,
    load_test_users,
    load_train,
    user_item_sets,
)
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_lightgcn import (  # noqa: E402
    TrainConfig as LightGCNConfig,
    fit as fit_lightgcn,
    make_score_fn as lightgcn_score_fn,
)

try:
    import xgboost as xgb
except ImportError as error:
    raise SystemExit("Install xgboost: python -m pip install xgboost") from error

try:
    from catboost import CatBoostClassifier
except ImportError as error:
    raise SystemExit("Install catboost: python -m pip install catboost") from error


TEXT_CACHE = OUTPUT_DIR / "zobbo0408_integrated_text_embeddings.npy"
IMAGE_CACHE = OUTPUT_DIR / "zobbo0408_image_embeddings.npy"
MODEL_DIR = OUTPUT_DIR / "zobbo0408_integrated_ranker"
TRAIN_A_CACHE = OUTPUT_DIR / "zobbo0408_integrated_train_A_expanded.pkl"
TRAIN_B_CACHE = OUTPUT_DIR / "zobbo0408_integrated_train_B_expanded.pkl"
TRAIN_A_SAMPLE = OUTPUT_DIR / "zobbo0408_integrated_train_A_sub20.pkl"
TRAIN_B_SAMPLE = OUTPUT_DIR / "zobbo0408_integrated_train_B_sub20.pkl"
TEST_A_CACHE = OUTPUT_DIR / "zobbo0408_integrated_test_A_expanded.pkl"
TEST_B_CACHE = OUTPUT_DIR / "zobbo0408_integrated_test_B_expanded.pkl"
ORDER_WINDOWS = (1, 3, 10, 30, 100)
ORDER_USER_BLOCK = 128
MAX_RSS_GIB = 24.0
EMBEDDING_ROW_BLOCK = 100_000

V7_DIR = Path(__file__).resolve().parent / "V7_XGB_CatBoost_MLP_RankerBlend"
sys.path.insert(0, str(V7_DIR))
import nn_ranker as NN  # noqa: E402


def current_rss_gib() -> float:
    """Print current resident memory without adding a dependency."""
    rss_kib = 0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kib = int(line.split()[1])
                break
    except OSError:
        pass
    return rss_kib / 1024 / 1024


def log_memory(stage: str, enforce: bool = False):
    rss = current_rss_gib()
    print(f"[memory] stage={stage} rss={rss:.2f}GiB limit={MAX_RSS_GIB:.1f}GiB")
    if enforce and rss > MAX_RSS_GIB:
        raise MemoryError(
            f"RSS safety limit exceeded at {stage}: {rss:.2f}GiB > "
            f"{MAX_RSS_GIB:.1f}GiB"
        )


def _as_text(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {val}" for key, val in value.items())
    if isinstance(value, (list, tuple)):
        return " ".join(map(str, value))
    return str(value)


def item_text_embeddings(dim: int = 128) -> np.ndarray:
    """Encode every provided metadata field; cache for later folds."""
    if TEXT_CACHE.exists():
        values = np.load(TEXT_CACHE)
        if values.shape == (N_ITEMS, dim):
            print(f"[text-cache] {TEXT_CACHE} shape={values.shape}")
            return values.astype(np.float32, copy=False)

    meta = load_item_meta().sort_values("item_id")
    fields = (
        "title", "main_category", "categories", "store", "features",
        "description", "details",
    )
    documents = [
        " ".join(_as_text(row.get(field)) for field in fields)
        for row in meta.to_dict("records")
    ]
    matrix = TfidfVectorizer(
        max_features=80_000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
    ).fit_transform(documents)
    values = TruncatedSVD(
        n_components=dim, n_iter=10, random_state=SEED
    ).fit_transform(matrix)
    values = normalize(values).astype(np.float32)
    np.save(TEXT_CACHE, values)
    print(f"[text-cache] saved={TEXT_CACHE} shape={values.shape}")
    return values


def image_embeddings() -> np.ndarray:
    """Load embeddings created solely from the supplied item image URLs."""
    if not IMAGE_CACHE.exists():
        raise FileNotFoundError(
            f"Missing {IMAGE_CACHE}. Run scripts/zobbo0408_image_model.py first."
        )
    values = np.load(IMAGE_CACHE).astype(np.float32)
    if values.shape[0] != N_ITEMS:
        raise ValueError(f"Unexpected image embedding shape: {values.shape}")
    return normalize(values).astype(np.float32)


def pair_values(matrix: sp.csr_matrix, users, items, chunk=1_000_000):
    result = np.empty(len(users), dtype=np.float32)
    for start in range(0, len(users), chunk):
        end = min(start + chunk, len(users))
        result[start:end] = np.asarray(
            matrix[users[start:end], items[start:end]]
        ).reshape(-1)
    return result


def row_cosine_blocked(
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    users: np.ndarray,
    items: np.ndarray,
    name: str,
):
    """Pairwise dot product without expanding all 12M embedding rows."""
    result = np.empty(len(users), dtype=np.float32)
    for start in range(0, len(users), EMBEDDING_ROW_BLOCK):
        end = min(start + EMBEDDING_ROW_BLOCK, len(users))
        result[start:end] = np.einsum(
            "ij,ij->i",
            user_embeddings[users[start:end]],
            item_embeddings[items[start:end]],
            optimize=True,
        ).astype(np.float32)
        if end % (EMBEDDING_ROW_BLOCK * 20) < EMBEDDING_ROW_BLOCK:
            log_memory(f"{name}-rows{end}", enforce=True)
    return result


class IntegratedFeatures:
    """Fold-safe user preferences and item attributes."""

    def __init__(self, train: pd.DataFrame, text: np.ndarray, image: np.ndarray):
        self.train = train.copy()
        self.text = text
        self.image = image
        self.meta = load_item_meta().sort_values("item_id").reset_index(drop=True)
        self._prepare_confidence()
        self._prepare_profiles()
        self._prepare_structured()
        self._prepare_ordering()

    def _prepare_confidence(self):
        reviews = load_reviews(["helpful_vote", "verified_purchase"])
        columns = ["user_id", "item_id", "helpful_vote", "verified_purchase"]
        frame = self.train.merge(reviews[columns], on=["user_id", "item_id"], how="left")
        frame["helpful_vote"] = frame["helpful_vote"].fillna(0).clip(lower=0)
        frame["verified_purchase"] = frame["verified_purchase"].fillna(False).astype(float)
        latest = float(frame["timestamp"].max())
        age_days = (latest - frame["timestamp"].to_numpy()) / 86_400_000.0
        recency = np.exp(-np.maximum(age_days, 0) / 730.0)
        rating = 0.5 + frame["rating"].to_numpy(np.float32) / 5.0
        verified = 1.0 + 0.25 * frame["verified_purchase"].to_numpy(np.float32)
        helpful = 1.0 + 0.05 * np.log1p(frame["helpful_vote"].to_numpy(np.float32))
        frame["confidence"] = rating * verified * helpful * (0.5 + 0.5 * recency)
        self.frame = frame

        grouped_item = frame.groupby("item_id", sort=False)
        self.item_pop = np.bincount(frame.item_id, minlength=N_ITEMS).astype(np.float32)
        self.item_conf = grouped_item.confidence.sum().reindex(range(N_ITEMS), fill_value=0).to_numpy(np.float32)
        self.item_rating = grouped_item.rating.mean().reindex(range(N_ITEMS), fill_value=0).to_numpy(np.float32)
        self.item_verified = grouped_item.verified_purchase.mean().reindex(range(N_ITEMS), fill_value=0).to_numpy(np.float32)
        self.item_helpful = grouped_item.helpful_vote.mean().reindex(range(N_ITEMS), fill_value=0).to_numpy(np.float32)

    def _prepare_profiles(self):
        users = self.frame.user_id.to_numpy(np.int32)
        items = self.frame.item_id.to_numpy(np.int32)
        weights = self.frame.confidence.to_numpy(np.float32)
        self.ui = sp.csr_matrix((weights, (users, items)), shape=(N_USERS, N_ITEMS))
        self.binary_ui = (self.ui > 0).astype(np.float32).tocsr()
        totals = np.asarray(self.ui.sum(axis=1)).reshape(-1).astype(np.float32)
        totals[totals == 0] = 1.0
        self.user_conf = totals
        self.user_text = normalize(self.ui @ self.text).astype(np.float32)
        self.user_image = normalize(self.ui @ self.image).astype(np.float32)

    def _prepare_structured(self):
        def codes(column):
            values = self.meta[column].fillna("").map(_as_text)
            return pd.factorize(values, sort=True)[0].astype(np.int32)

        self.category = codes("main_category")
        self.store = codes("store")
        categories = self.meta["categories"].map(_as_text)
        self.leaf = pd.factorize(categories.str.split().str[-1].fillna(""), sort=True)[0].astype(np.int32)

        self.preferences = []
        for values in (self.category, self.store, self.leaf):
            onehot = sp.csr_matrix(
                (np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), values)),
                shape=(N_ITEMS, int(values.max()) + 1),
            )
            pref = self.ui @ onehot
            pref = sp.diags(1.0 / self.user_conf) @ pref
            self.preferences.append(pref.tocsr())

        price = pd.to_numeric(self.meta["price"], errors="coerce").to_numpy(np.float32)
        median = float(np.nanmedian(price)) if np.isfinite(price).any() else 0.0
        self.price = np.nan_to_num(price, nan=median)
        mean = np.asarray(self.ui @ self.price).reshape(-1) / self.user_conf
        mean2 = np.asarray(self.ui @ (self.price ** 2)).reshape(-1) / self.user_conf
        self.user_price_mean = mean.astype(np.float32)
        self.user_price_std = np.sqrt(np.maximum(mean2 - mean ** 2, 1e-6)).astype(np.float32)

    def _prepare_ordering(self):
        order = np.asarray(load_user_order(), dtype=np.int32)
        if len(order) != N_USERS:
            raise ValueError(f"Unexpected user ordering length: {len(order)}")
        self.order = order
        self.order_position = np.empty(N_USERS, dtype=np.int32)
        self.order_position[order] = np.arange(N_USERS, dtype=np.int32)

    def _order_values_blocked(
        self,
        users: np.ndarray,
        items: np.ndarray,
        window: int,
        previous: bool,
    ) -> np.ndarray:
        """Score only requested pairs, never all users x items at once."""
        permutation = np.argsort(users, kind="stable")
        sorted_users = users[permutation]
        sorted_items = items[permutation]
        unique_users, first, counts = np.unique(
            sorted_users, return_index=True, return_counts=True
        )
        result = np.empty(len(users), dtype=np.float32)
        scale = max(window / 3.0, 1.0)
        direction = "prev" if previous else "next"

        for user_start in range(0, len(unique_users), ORDER_USER_BLOCK):
            user_end = min(user_start + ORDER_USER_BLOCK, len(unique_users))
            block_users = unique_users[user_start:user_end]
            positions = self.order_position[block_users]
            row_parts, col_parts, weight_parts = [], [], []
            for distance in range(1, window + 1):
                neighbour_positions = positions - distance if previous else positions + distance
                valid = (neighbour_positions >= 0) & (neighbour_positions < N_USERS)
                if not valid.any():
                    continue
                row_parts.append(np.flatnonzero(valid).astype(np.int32))
                col_parts.append(self.order[neighbour_positions[valid]])
                weight_parts.append(
                    np.full(int(valid.sum()), np.exp(-distance / scale), np.float32)
                )
            pair_start = first[user_start]
            pair_end = first[user_end - 1] + counts[user_end - 1]
            if not row_parts:
                result[permutation[pair_start:pair_end]] = 0.0
                continue
            neighbours = sp.csr_matrix(
                (
                    np.concatenate(weight_parts),
                    (np.concatenate(row_parts), np.concatenate(col_parts)),
                ),
                shape=(len(block_users), N_USERS),
            )
            denominator = np.asarray(neighbours.sum(axis=1)).reshape(-1)
            denominator[denominator == 0] = 1.0
            scores = (sp.diags(1.0 / denominator) @ neighbours @ self.binary_ui).tocsr()

            local_rows = np.repeat(
                np.arange(len(block_users), dtype=np.int32),
                counts[user_start:user_end],
            )
            values = np.asarray(
                scores[local_rows, sorted_items[pair_start:pair_end]]
            ).reshape(-1).astype(np.float32)
            result[permutation[pair_start:pair_end]] = values
            del neighbours, scores, local_rows, values

            if user_end % (ORDER_USER_BLOCK * 20) < ORDER_USER_BLOCK:
                log_memory(
                    f"ordering-{direction}-w{window}-users{user_end}",
                    enforce=True,
                )
        del permutation, sorted_users, sorted_items
        return result

    def add(self, frame: pd.DataFrame) -> pd.DataFrame:
        users = frame.user_id.to_numpy(np.int32)
        items = frame.item_id.to_numpy(np.int32)
        print(
            f"[embedding-blocked] feature=text row_block={EMBEDDING_ROW_BLOCK}"
        )
        frame["ip_text"] = row_cosine_blocked(
            self.user_text, self.text, users, items, "embedding-text"
        )
        log_memory("embedding-text-done", enforce=True)
        print(
            f"[embedding-blocked] feature=image row_block={EMBEDDING_ROW_BLOCK}"
        )
        frame["ip_image"] = row_cosine_blocked(
            self.user_image, self.image, users, items, "embedding-image"
        )
        log_memory("embedding-image-done", enforce=True)
        for name, values, preference in zip(
            ("category", "store", "leaf"),
            (self.category, self.store, self.leaf),
            self.preferences,
        ):
            frame[f"ip_{name}"] = pair_values(preference, users, values[items])
        frame["ip_price_z"] = np.abs(
            (self.price[items] - self.user_price_mean[users]) / self.user_price_std[users]
        )
        frame["ip_item_pop"] = np.log1p(self.item_pop[items])
        frame["ip_item_conf"] = np.log1p(self.item_conf[items])
        frame["ip_item_rating"] = self.item_rating[items]
        frame["ip_item_verified"] = self.item_verified[items]
        frame["ip_item_helpful"] = np.log1p(self.item_helpful[items])
        frame["ip_user_conf"] = np.log1p(self.user_conf[users])

        for window in ORDER_WINDOWS:
            for label, previous in (("prev", True), ("next", False)):
                print(
                    f"[ordering-blocked] direction={label} window={window} "
                    f"user_block={ORDER_USER_BLOCK}"
                )
                frame[f"ip_order_{label}_{window}"] = self._order_values_blocked(
                    users, items, window, previous
                )
                gc.collect()
                log_memory(f"ordering-{label}-w{window}-done", enforce=True)

        # Sanitize only newly added columns.  Assigning all numeric columns at
        # once duplicates the multi-gigabyte base frame and can trigger OOM.
        for column in [name for name in frame.columns if name.startswith("ip_")]:
            values = frame[column].to_numpy(copy=False)
            if np.issubdtype(values.dtype, np.floating):
                np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return frame


def add_user_ranks(frame: pd.DataFrame) -> pd.DataFrame:
    score_columns = [
        column for column in frame.columns
        if column.startswith("ip_") and column not in {"ip_price_z"}
    ]
    grouped = frame.groupby("user_id", sort=False)
    size = grouped["item_id"].transform("size").to_numpy(np.float32)
    for column in score_columns:
        print(f"[rank-feature] column={column}")
        rank = grouped[column].rank(ascending=False, method="average").to_numpy(np.float32)
        frame[f"r_{column}"] = rank / np.maximum(size, 1)
        del rank
        mean = grouped[column].transform("mean").to_numpy(np.float32)
        std = grouped[column].transform("std").fillna(0).to_numpy(np.float32)
        frame[f"z_{column}"] = (frame[column].to_numpy(np.float32) - mean) / (std + 1e-6)
        del mean, std
        gc.collect()
        log_memory(f"rank-{column}-done", enforce=True)
    return frame


def build_lightgcn_candidates(history, epochs, device):
    """Fit fold-safe LightGCN and return a score function.

    Its score is intentionally discarded after candidate selection because
    prior ablation showed that LightGCN is useful as a source, not a ranker
    feature.
    """
    config = LightGCNConfig(
        dim=64,
        layers=3,
        epochs=epochs,
        samples_per_epoch=300_000,
        lr=0.01,
        reg=1e-4,
        eval_every=max(epochs, 1),
        patience=1,
        eval_batch=512,
        seed=SEED,
        split="random",
        device=device,
    )
    model, graph, _, _ = fit_lightgcn(
        history,
        validation=None,
        config=config,
        fixed_epochs=epochs,
    )
    model.eval()
    with torch.no_grad():
        user_vectors, item_vectors = model.propagate(graph)
    return lightgcn_score_fn(user_vectors, item_vectors)


def expand_candidates(
    frame: pd.DataFrame,
    history: pd.DataFrame,
    truth,
    extra_k: int,
    epochs: int,
    device: str,
):
    if extra_k <= 0:
        return frame
    score_fn = build_lightgcn_candidates(history, epochs, device)
    seen = user_item_sets(history)
    users = frame.user_id.drop_duplicates().to_numpy(np.int32)
    user_parts, item_parts = [], []
    batch_size = 128
    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        scores = score_fn(batch_users)
        for row, user in enumerate(batch_users):
            blocked = seen.get(int(user), set())
            if blocked:
                scores[row, np.fromiter(blocked, dtype=np.int32)] = -np.inf
        width = min(extra_k, N_ITEMS)
        selected = np.argpartition(scores, -width, axis=1)[:, -width:]
        selected_scores = np.take_along_axis(scores, selected, axis=1)
        order = np.argsort(-selected_scores, axis=1)
        selected = np.take_along_axis(selected, order, axis=1).astype(np.int32)
        user_parts.append(np.repeat(batch_users, width))
        item_parts.append(selected.reshape(-1))
        if min(start + batch_size, len(users)) % 1600 < batch_size:
            print(
                f"[candidate-expansion] users={min(start + batch_size, len(users)):,}/"
                f"{len(users):,} extra_k={extra_k}"
            )
    new_users = np.concatenate(user_parts)
    new_items = np.concatenate(item_parts)
    new_frame = pd.DataFrame(0, index=np.arange(len(new_users)), columns=frame.columns)
    new_frame["user_id"] = new_users
    new_frame["item_id"] = new_items
    if "src" in new_frame:
        new_frame["src"] = np.int64(1 << 30)
    if "y" in new_frame:
        new_frame["y"] = np.fromiter(
            (
                int(int(item) in truth.get(int(user), set()))
                for user, item in zip(new_users, new_items)
            ),
            dtype=np.int8,
            count=len(new_frame),
        )
    before = len(frame)
    frame = pd.concat([frame, new_frame], ignore_index=True)
    frame.drop_duplicates(["user_id", "item_id"], keep="first", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    print(
        f"[candidate-expansion] added={len(frame) - before:,} "
        f"rows={len(frame):,} source=LightGCN-candidate-only"
    )
    del score_fn, new_frame
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return frame


def prepare_base_frame(
    path: Path,
    train_part: pd.DataFrame,
    include_oof_predictions: bool,
    truth,
    candidate_extra: int,
    lightgcn_epochs: int,
    device: str,
) -> pd.DataFrame:
    """Augment an existing validated candidate frame without changing labels."""
    # Build compact user/item profiles before the 10M+ row candidate frame is
    # resident.  This keeps profile construction away from the RAM peak.
    print("[preference-pack] building before candidate frame")
    pack = IntegratedFeatures(
        train_part,
        item_text_embeddings(),
        image_embeddings(),
    )
    log_memory("preference-pack-ready")
    print(f"[base-frame] loading={path}")
    frame = pd.read_pickle(path)
    log_memory("base-half-loaded")
    # Reuse the three calibrated out-of-fold predictions when their local
    # cache is available.  They are joined by key, never by physical row order.
    prediction_path = OUTPUT_DIR / "V8_local" / "pred8.npz"
    ui_path = OUTPUT_DIR / "V6_local" / "ob_ui.npy"
    if include_oof_predictions and prediction_path.exists() and ui_path.exists():
        pred = dict(np.load(prediction_path))
        pred_users, pred_items = np.load(ui_path)
        prediction_frame = pd.DataFrame(
            {
                "user_id": pred_users.astype(np.int32),
                "item_id": pred_items.astype(np.int32),
                "p_xgb": pred["xgb"].astype(np.float32),
                "p_cat": pred["cat"].astype(np.float32),
                "p_mlp": pred["mlp"].astype(np.float32),
            }
        )
        frame = frame.merge(prediction_frame, on=["user_id", "item_id"], how="left")
        frame[["p_xgb", "p_cat", "p_mlp"]] = frame[
            ["p_xgb", "p_cat", "p_mlp"]
        ].fillna(0)
        print(f"[base-predictions] joined={len(prediction_frame):,}")
    frame = expand_candidates(
        frame,
        train_part,
        truth,
        candidate_extra,
        lightgcn_epochs,
        device,
    )
    log_memory("candidates-expanded")
    frame = add_user_ranks(pack.add(frame))
    log_memory("integrated-features-ready")
    print(f"[integrated-frame] rows={len(frame):,} columns={len(frame.columns)}")
    return frame


def cached_integrated_frame(
    source: Path,
    cache: Path,
    history: pd.DataFrame,
    include_oof_predictions: bool,
    truth,
    candidate_extra: int,
    lightgcn_epochs: int,
    device: str,
):
    """Build expensive features once and reuse them for local/final stages."""
    if cache.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        print(f"[integrated-cache] loading={cache}")
        return pd.read_pickle(cache)
    frame = prepare_base_frame(
        source,
        history,
        include_oof_predictions,
        truth,
        candidate_extra,
        lightgcn_epochs,
        device,
    )
    pd.to_pickle(frame, cache)
    print(f"[integrated-cache] saved={cache}")
    return frame


def feature_columns(frame: pd.DataFrame):
    dropped = {"user_id", "item_id", "y", "pred", "src"}
    return [column for column in frame.columns if column not in dropped]


def sample_negatives(frame: pd.DataFrame, rate: float, seed: int):
    rng = np.random.default_rng(seed)
    keep = (frame.y.to_numpy() == 1) | (rng.random(len(frame)) < rate)
    return frame.loc[keep].reset_index(drop=True)


def train_xgb(train, valid, features, seed):
    model = xgb.XGBClassifier(
        n_estimators=2500, learning_rate=0.03, max_depth=0, max_leaves=63,
        grow_policy="lossguide", tree_method="hist", device="cuda",
        subsample=0.8, colsample_bytree=0.85, reg_lambda=10,
        objective="binary:logistic", eval_metric="logloss", random_state=seed,
        early_stopping_rounds=100,
    )
    model.fit(
        train[features], train.y,
        eval_set=[(valid[features], valid.y)], verbose=100,
    )
    return model


def train_cat(train, valid, features, seed):
    model = CatBoostClassifier(
        iterations=1800, depth=9, learning_rate=0.04, loss_function="Logloss",
        eval_metric="Logloss", task_type="GPU", random_seed=seed,
        l2_leaf_reg=10, verbose=100, allow_writing_files=False,
    )
    model.fit(train[features], train.y, eval_set=(valid[features], valid.y), early_stopping_rounds=100)
    return model


def fit_mlp_preprocessor(train: pd.DataFrame, features, sample=500_000):
    count = min(len(train), sample)
    values = train[features].sample(count, random_state=SEED).to_numpy(np.float32)
    return NN.Prep().fit(values)


def train_mlp(train, valid, features, prep, seed, epochs, use_validation=True):
    train_x = prep.transform(train[features].to_numpy(np.float32))
    if use_validation:
        valid_x = prep.transform(valid[features].to_numpy(np.float32))
        model, used_epochs = NN.fit(
            train_x,
            train.y.to_numpy(np.int8),
            valid_x,
            valid.y.to_numpy(np.int8),
            seed=seed,
            epochs=epochs,
        )
        del valid_x
    else:
        model, used_epochs = NN.fit(
            train_x,
            train.y.to_numpy(np.int8),
            seed=seed,
            epochs=epochs,
        )
    del train_x
    return model, used_epochs


def predict_models(models, frame, features, prep=None, chunk=1_000_000):
    result = np.zeros(len(frame), dtype=np.float64)
    for start in range(0, len(frame), chunk):
        end = min(start + chunk, len(frame))
        values = frame.iloc[start:end][features].to_numpy(np.float32)
        if prep is None:
            part = np.mean(
                [model.predict_proba(values)[:, 1] for model in models], axis=0
            )
        else:
            part = NN.predict(models, prep.transform(values))
        result[start:end] = part
    return result.astype(np.float32)


def fixed_blend(xgb_score, cat_score, mlp_score, cat_weight, mlp_weight):
    tree = (1.0 - cat_weight) * xgb_score + cat_weight * cat_score
    return ((1.0 - mlp_weight) * tree + mlp_weight * mlp_score).astype(np.float32)


def train_local_nine(train, valid, full_valid, features, args):
    local_dir = MODEL_DIR / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    xgb_models, cat_models, mlp_models = [], [], []
    xgb_rounds, cat_trees, mlp_epochs = [], [], []
    prep = fit_mlp_preprocessor(train, features)
    with (local_dir / "mlp_prep.pkl").open("wb") as file:
        pickle.dump(prep, file)
    for seed in args.seeds:
        xgb_model = train_xgb(train, valid, features, seed)
        cat_model = train_cat(train, valid, features, seed)
        mlp_model, used_epochs = train_mlp(
            train, valid, features, prep, seed, args.mlp_epochs, True
        )
        xgb_model.save_model(local_dir / f"xgb_seed{seed}.json")
        cat_model.save_model(local_dir / f"cat_seed{seed}.cbm")
        NN.save(mlp_model, local_dir / f"mlp_seed{seed}.pt")
        xgb_models.append(xgb_model)
        cat_models.append(cat_model)
        mlp_models.append(mlp_model)
        xgb_rounds.append(
            max(1, int(getattr(xgb_model, "best_iteration", 2499)) + 1)
        )
        cat_trees.append(max(1, int(cat_model.tree_count_)))
        mlp_epochs.append(used_epochs)
    xgb_score = predict_models(xgb_models, full_valid, features)
    cat_score = predict_models(cat_models, full_valid, features)
    mlp_score = predict_models(mlp_models, full_valid, features, prep)
    score = fixed_blend(
        xgb_score, cat_score, mlp_score, args.cat_weight, args.mlp_weight
    )
    complexity = {
        "xgb_rounds": max(1, int(np.median(xgb_rounds))),
        "cat_trees": max(1, int(np.median(cat_trees))),
        "mlp_epochs": max(1, int(np.median(mlp_epochs))),
    }
    print(f"[selected-complexity] {complexity}")
    return score, complexity


def train_final_nine(train, features, args, complexity):
    """Retrain 3 XGB + 3 CatBoost + 3 MLP models on all A+B users."""
    final_dir = MODEL_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    prep = fit_mlp_preprocessor(train, features)
    with (final_dir / "mlp_prep.pkl").open("wb") as file:
        pickle.dump(prep, file)

    xgb_models, cat_models, mlp_models = [], [], []
    for seed in args.seeds:
        # Local early stopping selected complexity.  Final fitting therefore
        # immediately uses every A+B row without another holdout run.
        rounds = complexity["xgb_rounds"]
        xgb_model = xgb.XGBClassifier(
            n_estimators=rounds,
            learning_rate=0.03,
            max_depth=0,
            max_leaves=63,
            grow_policy="lossguide",
            tree_method="hist",
            device="cuda",
            subsample=0.8,
            colsample_bytree=0.85,
            reg_lambda=10,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
        )
        xgb_model.fit(train[features], train.y, verbose=False)

        cat_iterations = complexity["cat_trees"]
        cat_model = CatBoostClassifier(
            iterations=cat_iterations,
            depth=9,
            learning_rate=0.04,
            loss_function="Logloss",
            task_type="GPU",
            random_seed=seed,
            l2_leaf_reg=10,
            verbose=100,
            allow_writing_files=False,
        )
        cat_model.fit(train[features], train.y)
        mlp_model, _ = train_mlp(
            train,
            train.iloc[:1],
            features,
            prep,
            seed,
            complexity["mlp_epochs"],
            False,
        )

        xgb_model.save_model(final_dir / f"xgb_seed{seed}.json")
        cat_model.save_model(final_dir / f"cat_seed{seed}.cbm")
        NN.save(mlp_model, final_dir / f"mlp_seed{seed}.pt")
        xgb_models.append(xgb_model)
        cat_models.append(cat_model)
        mlp_models.append(mlp_model)
        print(
            f"[final-models] seed={seed} xgb_rounds={rounds} "
            f"cat_trees={cat_iterations} mlp_epochs={complexity['mlp_epochs']}"
        )

    return xgb_models, cat_models, mlp_models, prep


def predict_final_nine(bundle, test, features, args, part_name):
    """Predict one test half and immediately persist all nine outputs."""
    final_dir = MODEL_DIR / "final"
    xgb_models, cat_models, mlp_models, prep = bundle

    def predict_and_save(family, models, preprocessing=None):
        total = np.zeros(len(test), dtype=np.float64)
        for seed, model in zip(args.seeds, models):
            values = predict_models([model], test, features, preprocessing)
            np.save(final_dir / f"test_{part_name}_{family}_seed{seed}.npy", values)
            total += values
            print(
                f"[test-prediction] part={part_name} family={family} "
                f"seed={seed} rows={len(values):,}"
            )
            del values
        return (total / len(models)).astype(np.float32)

    xgb_score = predict_and_save("xgb", xgb_models)
    cat_score = predict_and_save("cat", cat_models)
    mlp_score = predict_and_save("mlp", mlp_models, prep)
    return fixed_blend(
        xgb_score, cat_score, mlp_score, args.cat_weight, args.mlp_weight
    )


def submission_recommendations(test, scores, train):
    work = test[["user_id", "item_id"]].copy()
    work["score"] = scores
    work.sort_values(["user_id", "score"], ascending=[True, False], inplace=True)
    seen = user_item_sets(train)
    popularity = train.item_id.value_counts().index.to_numpy(np.int32)
    result = {}
    for user, group in work.groupby("user_id", sort=False):
        blocked = seen.get(int(user), set())
        chosen = []
        for item in group.item_id:
            item = int(item)
            if item not in blocked and item not in chosen:
                chosen.append(item)
            if len(chosen) == 20:
                break
        if len(chosen) < 20:
            for item in popularity:
                item = int(item)
                if item not in blocked and item not in chosen:
                    chosen.append(item)
                if len(chosen) == 20:
                    break
        result[int(user)] = chosen
    return result


def top20_recall(frame: pd.DataFrame, scores, truth):
    work = frame[["user_id", "item_id"]].copy()
    work["score"] = scores
    work.sort_values(["user_id", "score"], ascending=[True, False], inplace=True)
    recs = work.groupby("user_id", sort=False).head(20).groupby("user_id").item_id.apply(list).to_dict()
    # Local frames can contain only the V8 B-user half.  Restrict the metric
    # denominator to those users instead of accidentally halving the score.
    evaluated_users = set(frame.user_id.astype(int).unique().tolist())
    local_truth = {user: items for user, items in truth.items() if user in evaluated_users}
    return recall_at_k(recs, local_truth, 20)


def reciprocal_user_rank(frame: pd.DataFrame, scores, offset=20.0):
    work = pd.DataFrame(
        {
            "user_id": frame.user_id.to_numpy(np.int32),
            "score": np.asarray(scores, np.float32),
        }
    )
    ranks = work.groupby("user_id", sort=False).score.rank(
        ascending=False, method="first"
    ).to_numpy(np.float32)
    return 1.0 / (offset + ranks)


def local_v8_scores(frame: pd.DataFrame, cat_weight: float, mlp_weight: float):
    prediction_path = OUTPUT_DIR / "V8_local" / "pred8.npz"
    ui_path = OUTPUT_DIR / "V6_local" / "ob_ui.npy"
    if not prediction_path.exists() or not ui_path.exists():
        raise FileNotFoundError("V8 local predictions are required for safe blending")
    values = dict(np.load(prediction_path))
    users, items = np.load(ui_path)
    base = pd.DataFrame(
        {
            "user_id": users.astype(np.int32),
            "item_id": items.astype(np.int32),
            "xgb": values["xgb"].astype(np.float32),
            "cat": values["cat"].astype(np.float32),
            "mlp": values["mlp"].astype(np.float32),
        }
    )
    base["v8"] = fixed_blend(
        base.xgb.to_numpy(),
        base.cat.to_numpy(),
        base.mlp.to_numpy(),
        cat_weight,
        mlp_weight,
    )
    aligned = frame[["user_id", "item_id"]].merge(
        base[["user_id", "item_id", "v8"]],
        on=["user_id", "item_id"],
        how="left",
        sort=False,
    )
    return aligned.v8.fillna(-1e9).to_numpy(np.float32)


def choose_safe_blend(frame, integrated_scores, truth, args):
    v8_scores = local_v8_scores(frame, args.cat_weight, args.mlp_weight)
    integrated_rank = reciprocal_user_rank(frame, integrated_scores)
    v8_rank = reciprocal_user_rank(frame, v8_scores)
    best_alpha, best_score = 0.0, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        values = (1.0 - alpha) * v8_rank + alpha * integrated_rank
        score = top20_recall(frame, values, truth)
        print(f"[safe-blend] integrated_weight={alpha:.2f} Recall@20={score:.5f}")
        if score > best_score:
            best_alpha, best_score = float(alpha), float(score)
    print(
        f"[safe-blend-best] Recall@20={best_score:.5f} "
        f"integrated_weight={best_alpha:.2f}"
    )
    # Experiment policy: always emit the newly trained model so every
    # development step remains measurable.  V8/grid results are diagnostics,
    # not an automatic fallback.
    integrated_score = top20_recall(frame, integrated_rank, truth)
    print(
        f"[selection-policy] forced=integrated integrated_weight=1.00 "
        f"Recall@20={integrated_score:.5f} diagnostic_best_weight={best_alpha:.2f}"
    )
    return integrated_rank, 1.0, integrated_score


def load_v8_submission(path: Path):
    frame = pd.read_csv(path)
    ranks = {}
    for user, items in zip(frame.user_id, frame.item_id.astype(str)):
        ranks[int(user)] = {
            int(item): rank
            for rank, item in enumerate(items.split(), start=1)
        }
    return ranks


def final_safe_blend(test, integrated_scores, v8_submission: Path, alpha: float):
    integrated_rank = reciprocal_user_rank(test, integrated_scores)
    v8_ranks = load_v8_submission(v8_submission)
    users = test.user_id.to_numpy(np.int32)
    items = test.item_id.to_numpy(np.int32)
    v8_score = np.fromiter(
        (
            1.0 / (20.0 + v8_ranks.get(int(user), {}).get(int(item), 1_000_000))
            for user, item in zip(users, items)
        ),
        dtype=np.float32,
        count=len(test),
    )
    return ((1.0 - alpha) * v8_score + alpha * integrated_rank).astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Integrated Ranker")
    parser.add_argument("--base-fold", type=Path, required=True, help="Existing full V8 fold pickle")
    parser.add_argument(
        "--test-frame",
        type=Path,
        default=OUTPUT_DIR / "kwonyeonghun_F9_test.pkl",
        help="V8 full-history candidate/feature frame",
    )
    parser.add_argument("--negative-rate", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--cat-weight", type=float, default=0.15)
    parser.add_argument("--mlp-weight", type=float, default=0.40)
    parser.add_argument("--mlp-epochs", type=int, default=9)
    parser.add_argument("--candidate-extra", type=int, default=100)
    parser.add_argument("--lightgcn-epochs", type=int, default=240)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--v8-submission",
        type=Path,
        default=ROOT
        / "scripts"
        / "V8_MultiFold16_RankerBlend"
        / "results"
        / "1118_1852_kwonyeonghun_V8_f16_cat0.3_mlp0.2_w0.5_raw.csv",
    )
    parser.add_argument(
        "--final-after-local",
        action="store_true",
        help="After local Recall@20, refit 9 models on A+B and create submission",
    )
    parser.add_argument(
        "--prepare-test",
        action="store_true",
        help="Create the V8 full-history test frame if it is missing",
    )
    parser.add_argument("--submission-name", default="zobbo0408_integrated_ranker")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    full_history = load_train()
    train_part, validation = split_per_user(full_history, seed=SEED)
    truth = gt_from_df(validation)

    stem = args.base_fold.stem
    source_a = args.base_fold.with_name(stem + "_A.pkl")
    source_b = args.base_fold.with_name(stem + "_B.pkl")
    if not source_a.exists() or not source_b.exists():
        raise FileNotFoundError(
            f"V8 A/B halves are required: {source_a}, {source_b}"
        )

    print("[memory-stage] building/loading A half")
    frame_a = cached_integrated_frame(
        source_a,
        TRAIN_A_CACHE,
        train_part,
        include_oof_predictions=False,
        truth=truth,
        candidate_extra=args.candidate_extra,
        lightgcn_epochs=args.lightgcn_epochs,
        device=args.device,
    )
    features = feature_columns(frame_a)
    train_frame = sample_negatives(frame_a, args.negative_rate, SEED)
    pd.to_pickle(train_frame, TRAIN_A_SAMPLE)
    del frame_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[memory-stage] building/loading B half")
    full_valid = cached_integrated_frame(
        source_b,
        TRAIN_B_CACHE,
        train_part,
        include_oof_predictions=False,
        truth=truth,
        candidate_extra=args.candidate_extra,
        lightgcn_epochs=args.lightgcn_epochs,
        device=args.device,
    )
    valid_frame = sample_negatives(full_valid, args.negative_rate, SEED + 1)
    pd.to_pickle(valid_frame, TRAIN_B_SAMPLE)
    print(f"[dataset] train={len(train_frame):,} valid={len(valid_frame):,} features={len(features)}")

    blended, selected_complexity = train_local_nine(
        train_frame, valid_frame, full_valid, features, args
    )
    integrated_score = top20_recall(full_valid, blended, truth)
    print(f"[validation] Integrated-Ranker Recall@20={integrated_score:.5f}")
    blended, safe_alpha, score = choose_safe_blend(
        full_valid, blended, truth, args
    )
    metadata = {
        "score": float(score),
        "integrated_score": float(integrated_score),
        "safe_integrated_weight": float(safe_alpha),
        "features": features, "seeds": args.seeds,
        "cat_weight": args.cat_weight, "mlp_weight": args.mlp_weight,
        "negative_rate": args.negative_rate,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not args.final_after_local:
        return
    # B full frame is no longer needed after local scoring.  Keep only its
    # sampled rows, then train final models on sampled A+B.
    del full_valid, blended
    gc.collect()
    final_train = pd.concat([train_frame, valid_frame], ignore_index=True)
    print(
        f"[final-dataset] A+B rows={len(final_train):,} "
        f"features={len(features)}"
    )
    final_bundle = train_final_nine(
        final_train,
        features,
        args,
        selected_complexity,
    )
    del final_train, train_frame, valid_frame
    gc.collect()
    if not args.v8_submission.exists():
        raise FileNotFoundError(
            f"Safe-blend V8 submission is missing: {args.v8_submission}"
        )

    prediction_parts = []
    helper = ROOT / "scripts" / "zobbo0408_v8_test_half.py"
    for part, cache in (("A", TEST_A_CACHE), ("B", TEST_B_CACHE)):
        source = OUTPUT_DIR / f"kwonyeonghun_F9_test_{part}.pkl"
        if not source.exists():
            if not args.prepare_test:
                raise FileNotFoundError(
                    f"Missing {source}. Add --prepare-test to build it automatically."
                )
            print(f"[prepare-test-half] part={part}")
            subprocess.run(
                [sys.executable, "-u", str(helper), "--part", part],
                cwd=ROOT,
                check=True,
            )
        test_part = cached_integrated_frame(
            source,
            cache,
            full_history,
            include_oof_predictions=False,
            truth={},
            candidate_extra=args.candidate_extra,
            lightgcn_epochs=args.lightgcn_epochs,
            device=args.device,
        )
        scores = predict_final_nine(
            final_bundle, test_part, features, args, part
        )
        scores = final_safe_blend(
            test_part,
            scores,
            args.v8_submission,
            safe_alpha,
        )
        prediction_parts.append(
            pd.DataFrame(
                {
                    "user_id": test_part.user_id.to_numpy(np.int32),
                    "item_id": test_part.item_id.to_numpy(np.int32),
                    "score": scores,
                }
            )
        )
        del test_part, scores
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    test_predictions = pd.concat(prediction_parts, ignore_index=True)
    recommendations = submission_recommendations(
        test_predictions,
        test_predictions.score.to_numpy(np.float32),
        full_history,
    )
    test_users = load_test_users()
    path = save_submission(
        recommendations,
        test_users,
        args.submission_name,
        user_item_sets(full_history),
    )
    print(f"[submission] ready={path}")


if __name__ == "__main__":
    main()
