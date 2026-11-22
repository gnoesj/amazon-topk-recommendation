"""Interacted Ranker v5: precision-gated candidates and an OOF meta ranker.

Design changes from v4
----------------------
* Reuse the stronger, leaderboard-validated V3 XGBoost/MLP/DCN/CatBoost
  checkpoints instead of rebuilding 32 huge sample matrices.
* Add the team-validated L3AE-Qwen Top-100 candidate source and score/rank.
* Keep RecVAE and exact Ordering as candidate-only sources with tunable K.
* Remove LambdaRank and image FREEDOM from the main path.
* Train a leakage-free cross-fitted binary XGBoost stacker using real OOF
  false positives as hard negatives and source/rank reliability features.

The current v4 run and all v3/v4 caches are read-only.  V5 writes only below
``outputs/zobbo0408_interacted_ranker_v5``.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import zobbo0408_interacted_ranker_v3 as V3  # noqa: E402

# Capture V3 state before importing V4, whose module registration appends new
# source bits to the shared feature module.
FT, R, E15, NN, SL = V3.FT, V3.R, V3.E15, V3.NN, V3.SL
V3_SOURCE_NAMES = tuple(name for name, *_ in FT.SOURCES)
V3_SOURCE_BITS = dict(FT.BIT)
V3_SOURCE_ROWS = tuple(FT.SOURCES)
_v3_feature_list = V3.feature_list
_v3_train_side = V3.train_side
_v3_predict_components = V3.predict_components
_v3_simplex_bundle = V3.simplex_bundle
# V4 replaces these V2 callables when its hooks are installed.  V5 deliberately
# uses the lighter text+attribute FREEDOM, so preserve the original functions
# before importing V4 instead of depending on removed V4 private aliases.
_base_fold_embedding = V3.V2.fold_embedding
_base_full_embedding = V3.V2.full_embedding

import zobbo0408_interacted_ranker_v4 as V4  # noqa: E402
from zobbo0408_v5_features import (  # noqa: E402
    DINPreferencePack, L3AEBundle, configure_sources, load_din_embeddings,
    load_qwen_embeddings, load_semantic_matrix, make_v5_builder, SeanV10FeaturePack,
    ProfileCandidatePack,
)
from zobbo0408_v5_advanced import load_bundle, train_bundle  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402


CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v5"
MODELS = CACHE / "models"
PREDICTIONS = CACHE / "predictions"
POLICY_PATH = CACHE / "policy.json"
META_MODEL_PATH = MODELS / "oof_meta_full.json"
META_TREES_PATH = MODELS / "oof_meta_full.trees"
ENCODER_PATH = MODELS / "source_precision.pkl"
META_COLUMNS_PATH = MODELS / "meta_columns.json"
META_DATA_CACHE = CACHE / "local_oof_samples_ab_feature2.pkl"
META_SHARDS = CACHE / "local_oof_shards_feature2"
DEEP_PREFLIGHT_MARKER = CACHE / "deep_preflight_feature2.ok"
ADVANCED_DIR = MODELS / "advanced_full"
EVAL_FOLDS = V4.EVAL_FOLDS
DEFAULT_P_FOLDS = V4.DEFAULT_P_FOLDS

BASE_WEIGHTS = np.array([.45, .15, .10, .30], np.float32)
RANKER_NAMES = ("xgb", "mlp", "dcn", "cat")
SOURCE_SPECS = {
    "l3q": ("l3q_100", "r_l3q"),
    "recvae": ("recvae_100", "r_recvae"),
    "ordering": ("ordering_v4_100", "r_order_v4"),
    "freedom": ("freedom_50", "r_freedom"),
    "simplex": ("simplex_50", "r_simplex"),
    "multvae": ("vae_100", "r_vae"),
    "profile": ("profile_100", "r_profile"),
}
ORDER_EXACT_COLUMNS = tuple(
    f"ord_exact_{direction}{distance}"
    for direction in ("m", "p") for distance in (1, 2, 3, 5, 10, 30, 100)
)
RAW_META_COLUMNS = (
    "r_l3q", "z_l3q", "pct_l3q", "r_recvae", "z_recvae", "pct_recvae",
    "r_order_v4", "z_order_v4", "pct_order_v4", "z_freedom", "pct_freedom",
    "z_simplex", "pct_simplex", "z_vae", "r_vae",
    "i_pop", "i_mean_rating", "i_rating_number", "i_price",
    "u_n", "u_span", "u_sameday", "v3_hist_len", "v3_taste_narrow",
    "rev_sem_margin", "rev_tfidf_margin", "pref_store", "pref_leaf",
    "pref_cat2", "pref_price", "pref_rating", "ord_repeat_exact",
    "ord_exact_common", "ord_repeat_windows", "ord_near_common",
    "din_sem_top1", "din_sem_top3", "din_sem_top5", "din_sem_recent",
    "din_sem_pos1", "din_sem_pos3", "din_sem_neg1", "din_sem_neg3",
    "din_sem_margin", "din_cf_top1", "din_cf_top3", "din_cf_top5",
    "din_cf_recent", "din_store_match", "din_leaf_match", "din_cat2_match",
    "din_pos_missing", "din_neg_missing",
    "lc_overlap", "lc_gap", "lc_inside", "u_gift", "u_size", "u_review_len",
    "u_verified_ratio", "u_helpful_mean",
    "sib_cnt", "dept_share", "s_ease_pos", "s_ease_neg", "s_ease_margin",
    "ease_pos_missing", "ease_neg_missing",
    "z_pos_weighted", "z_neg_avoid", "z_recent3", "z_recent5", "z_recent10",
    "z_long_ease", "z_cond_pop", "z_profile", "pct_profile", "profile_quota",
    "din_sem_recent3", "din_sem_recent5", "din_sem_recent10", "din_sem_short_long",
    "din_cf_recent3", "din_cf_recent5", "din_cf_recent10", "din_cf_short_long",
    "candidate_family_count", "candidate_leaf_count", "candidate_source_count",
    "dynamic_support_count", "dynamic_active_sources",
    *ORDER_EXACT_COLUMNS,
)

_ARGS = None
_CURRENT_FOLD = None
_V5_BUILDER = None
_QWEN = None
_SEMANTIC = None
_DIN = None
_META_MODEL = None
_META_TREES = None
_PRECISION_ENCODER = None
_META_COLUMNS = None
_ADVANCED_BUNDLE = None


def log(message):
    print(message, flush=True)


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _ARGS is not None and getattr(_ARGS, "memory_limit_gb", 0) > 0:
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            rss_gb = pages * os.sysconf("SC_PAGE_SIZE") / 2**30
            if rss_gb > _ARGS.memory_limit_gb:
                raise MemoryError(
                    f"V5 RSS {rss_gb:.2f}GiB exceeded safety limit "
                    f"{_ARGS.memory_limit_gb:.1f}GiB; caches are preserved for resume"
                )
        except FileNotFoundError:
            pass


def prediction_path(kind, fold):
    return PREDICTIONS / f"{kind}_{fold}.pkl"


def _read_sorted_prediction(path):
    """Load one prediction cache as compact sorted arrays."""
    frame = pd.read_pickle(path)
    keys = frame.index.to_numpy(np.int64, copy=True)
    values = frame["pred"].to_numpy(np.float32, copy=True)
    del frame
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    del order
    if len(keys) > 1 and np.any(keys[1:] == keys[:-1]):
        raise ValueError(f"duplicate prediction keys: {path}")
    log(f"[merge-read] {Path(path).name} rows={len(keys):,}")
    return keys, values


def _memory_safe_average_p(paths):
    """Average P caches one at a time instead of concatenating eight frames."""
    acc_keys = total = total_sq = count = None
    for number, path in enumerate(paths, 1):
        keys, values = _read_sorted_prediction(path)
        if acc_keys is None:
            acc_keys = keys
            total = values.copy(); total_sq = values * values
            count = np.ones(len(values), np.uint8)
        else:
            union = np.union1d(acc_keys, keys)
            new_total = np.zeros(len(union), np.float32)
            new_total_sq = np.zeros(len(union), np.float32)
            new_count = np.zeros(len(union), np.uint8)
            position = np.searchsorted(union, acc_keys)
            new_total[position] = total; new_total_sq[position] = total_sq
            new_count[position] = count
            del position, acc_keys, total, total_sq, count
            position = np.searchsorted(union, keys)
            new_total[position] += values
            new_total_sq[position] += values * values
            new_count[position] += 1
            del position, keys, values
            acc_keys, total, total_sq, count = union, new_total, new_total_sq, new_count
        log(f"[merge-P] {number}/{len(paths)} union_rows={len(acc_keys):,}")
        release()
    mean = total / np.maximum(count, 1)
    std = np.zeros(len(mean), np.float32)
    multiple = count > 1
    variance = (total_sq[multiple] - total[multiple] ** 2 / count[multiple]) / (count[multiple] - 1)
    std[multiple] = np.sqrt(np.maximum(variance, 0)).astype(np.float32)
    del total, total_sq, count, multiple, variance
    release()
    return acc_keys, mean.astype(np.float32, copy=False), std


def memory_safe_cached_submission(args):
    """Merge completed V5 Q/P caches with bounded RAM."""
    q_path = prediction_path("Q", "test")
    p_paths = [prediction_path("P", fold) for fold in args.p_folds]
    missing = [path for path in (q_path, *p_paths) if not path.exists()]
    if missing:
        raise FileNotFoundError("missing cached prediction(s): " + ", ".join(map(str, missing)))
    p_keys, p_values, p_std = _memory_safe_average_p(p_paths)
    q_keys, q_values = _read_sorted_prediction(q_path)
    keys = np.union1d(q_keys, p_keys)
    q_full = np.zeros(len(keys), np.float32)
    p_full = np.zeros(len(keys), np.float32)
    std_full = np.zeros(len(keys), np.float32)
    position = np.searchsorted(keys, q_keys); q_full[position] = q_values
    del position, q_keys, q_values
    position = np.searchsorted(keys, p_keys)
    p_full[position] = p_values; std_full[position] = p_std
    del position, p_keys, p_values, p_std
    users = (keys // 100000).astype(np.int32)
    items = (keys % 100000).astype(np.int32)
    del keys
    full = load_train()
    if args.qp_mode == "fixed":
        weight = float(np.clip(args.p_weight, 0, 1))
        score = ((1 - weight) * q_full + weight * p_full).astype(np.float32)
    else:
        counts = np.bincount(full.user_id, minlength=36043).astype(np.float32)
        rows = np.bincount(users, minlength=36043).astype(np.float32)
        instability = np.bincount(users, weights=std_full, minlength=36043).astype(np.float32)
        instability /= np.maximum(rows, 1)
        if instability.max() > 0: instability /= instability.max()
        weight = np.clip(
            args.p_weight + .15 * instability[users]
            + .08 * (counts[users] >= 25) - .08 * (counts[users] <= 10), .25, .80,
        ).astype(np.float32)
        score = ((1 - weight) * q_full + weight * p_full).astype(np.float32)
        del counts, rows, instability, weight
    del q_full, p_full, std_full
    release()
    recommendations = R.top_k(users, items, score)
    del users, items, score
    release()
    path = V3.save_submission(
        recommendations, load_test_users(), args.submission_name,
        seen=user_item_sets(full),
    )
    log(f"[submission] ready={path}")
    return path


def final_submission_memory_safe(models_a, models_b, features, cat_features, policy, args):
    """Generate caches normally, then perform only the final union incrementally."""
    full = load_train(); metadata = FT.load_M(); assets = V3.V2.FreedomAssets()
    q = V3.build_q(full, models_a, models_b, features, cat_features, policy, args, assets)
    del q; release()
    for fold in args.p_folds:
        p = V3.build_p_fold(
            fold, full, models_a, models_b, features, cat_features,
            policy, args, metadata, assets,
        )
        del p; release()
    assets.close(); del assets, metadata
    release()
    return memory_safe_cached_submission(args)


def _semantic():
    global _QWEN, _SEMANTIC
    if _QWEN is None:
        _QWEN = load_qwen_embeddings(_ARGS.qwen_batch)
    if _SEMANTIC is None:
        _SEMANTIC = load_semantic_matrix(_QWEN, _ARGS.l3_lam_f)
    return _SEMANTIC


def _din_embedding():
    global _DIN, _QWEN
    if _QWEN is None:
        _QWEN = load_qwen_embeddings(_ARGS.qwen_batch)
    if _DIN is None:
        _DIN = load_din_embeddings(_QWEN, _ARGS.din_dimensions)
    return _DIN


def simplex_bundle(fold, history, args):
    global _CURRENT_FOLD
    _CURRENT_FOLD = fold
    return _v3_simplex_bundle(fold, history, args)


def build_context(history, metadata, freedom_state, sx_bundle, args):
    fold = "unknown" if _CURRENT_FOLD is None else _CURRENT_FOLD
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recvae = V4.ensure_recvae(V4.recvae_path(fold), history, V4.recvae_config(args), device)
    ordering = V4.StrongOrderingPack(history)
    l3 = L3AEBundle(history, _semantic(), lam=args.l3_lam, gamma=args.l3_gamma)
    builder = _V5_BUILDER(history, metadata)
    profile = ProfileCandidatePack(history, builder.B)
    builder = builder.configure_v5(freedom_state, sx_bundle, recvae, ordering, l3, profile)
    review = V3.ReviewPreferencePack(history, metadata, args.review_features)
    legacy_ordering = V3.OrderingPack(history)
    din = DINPreferencePack(history, _din_embedding(), sx_bundle, metadata)
    sean = SeanV10FeaturePack(history, metadata, builder.B)
    return builder, review, legacy_ordering, din, sean


def build_base_frame(context, users, validation=None):
    builder, _, ordering, _, _ = context
    frame = builder.build(users, batch=192)
    if validation is not None:
        frame = FT.label(frame, validation)
    frame = FT.add_rank_features(frame, R.RANKED)
    # Per-user dynamic candidate budgets.  Multi-source candidates are always
    # retained; only weak, source-exclusive tails are pruned.
    hist = builder.profile_pack.length[frame.user_id.to_numpy(np.int32)]
    narrow = frame.get("v3_taste_narrow", pd.Series(np.zeros(len(frame)))).to_numpy(np.float32)
    src = frame.src.to_numpy(np.uint32)
    supported = np.zeros(len(frame), np.int16)
    active_sources = np.zeros(len(frame), np.int16)
    budget_specs = (
        ("l3q_100", "r_l3q", np.where(hist <= 10, 100, 70)),
        ("recvae_100", "r_recvae", np.where(hist >= 20, 100, 65)),
        ("ordering_v4_100", "r_order_v4", np.where(hist <= 15, 80, 100)),
        ("profile_100", "r_profile", np.where((hist <= 10) | (narrow > .5), 100, 65)),
        ("freedom_50", "r_freedom", np.where(hist <= 10, 50, 30)),
        ("simplex_50", "r_simplex", np.where(hist >= 15, 50, 35)),
    )
    for source, rank_column, quota in budget_specs:
        bit = np.uint32(FT.BIT.get(source, 0)); active = (src & bit) != 0
        active_sources += active
        if rank_column in frame:
            supported += active & (frame[rank_column].to_numpy(np.float32) <= quota)
    keep = (active_sources == 0) | (supported > 0) | (np.fromiter(
        (int(value).bit_count() for value in src), np.int16, len(src),
    ) >= 2)
    frame = frame.loc[keep].reset_index(drop=True)
    frame["dynamic_support_count"] = supported[keep].astype(np.float32)
    frame["dynamic_active_sources"] = active_sources[keep].astype(np.float32)
    frame = ordering.add(frame)
    return V3.sanitize(frame)


def finish_frame(context, frame):
    frame = context[1].add(frame)
    frame = context[3].add(frame)
    frame = context[4].add(frame)
    groups = frame.groupby("user_id", sort=False)
    frame["candidate_source_count"] = np.fromiter(
        (int(value).bit_count() for value in frame.src.to_numpy(np.uint32)),
        np.float32, len(frame),
    )
    family = context[4].family[frame.item_id.to_numpy(np.int32)]
    frame["candidate_family_count"] = pd.Series(family).groupby(
        [frame.user_id.to_numpy(), family], sort=False,
    ).transform("size").to_numpy(np.float32)
    leaf = context[3].leaf[frame.item_id.to_numpy(np.int32)]
    frame["candidate_leaf_count"] = pd.Series(leaf).groupby(
        [frame.user_id.to_numpy(), leaf], sort=False,
    ).transform("size").to_numpy(np.float32)
    return V3.sanitize(frame)


def build_frame(context, users, validation=None, unlabeled_only=False):
    frame = build_base_frame(context, users, validation)
    if unlabeled_only:
        frame = frame.loc[frame.y.to_numpy() == 0].reset_index(drop=True)
    frame = finish_frame(context, frame)
    log(f"[v5-frame] rows={len(frame):,} columns={frame.shape[1]}")
    return frame


def predict_components(frame, models, features, cat_features, negative_rate,
                       cat_negative_keep, mlp_negative_keep):
    """Use V3 rankers; hide every post-V3 source bit from their old src feature."""
    original = frame.src.to_numpy(np.uint32, copy=True)
    remapped = np.zeros(len(frame), np.uint32)
    # V4 prunes nested sources and rebuilds bit positions.  Translate active
    # bits by source name so V3 receives exactly the representation it saw in
    # training rather than a numerically masked but semantically shifted value.
    for name in V3_SOURCE_NAMES:
        current_bit = FT.BIT.get(name)
        if current_bit is None:
            continue
        active = (original & np.uint32(current_bit)) != 0
        remapped[active] |= np.uint32(V3_SOURCE_BITS[name])
    frame.loc[:, "src"] = remapped
    try:
        values = _v3_predict_components(
            frame, models, features, cat_features,
            negative_rate, cat_negative_keep, mlp_negative_keep,
        )
    finally:
        frame.loc[:, "src"] = original
    return tuple(np.asarray(value, np.float32) for value in values)


def _group_ids(frame):
    users = frame.user_id.to_numpy(np.int64)
    if "eval_fold" in frame:
        return frame.eval_fold.to_numpy(np.int64) * 100_000 + users
    return users


def _component_rank(groups, values):
    return pd.Series(values).groupby(groups, sort=False).rank(ascending=False, pct=True).to_numpy(np.float32)


def _bins(frame, rank_column):
    rank = frame.get(rank_column, pd.Series(np.full(len(frame), 9999))).to_numpy(np.float32)
    hist = frame.get("v3_hist_len", pd.Series(np.zeros(len(frame)))).to_numpy(np.float32)
    pop = frame.get("i_pop", pd.Series(np.zeros(len(frame)))).to_numpy(np.float32)
    rank_bin = np.digitize(rank, [10, 30, 100, 300]).astype(np.int16)
    hist_bin = np.digitize(hist, [10, 24]).astype(np.int16)
    pop_bin = np.digitize(pop, [2, 10, 50, 200]).astype(np.int16)
    return rank_bin * 100 + hist_bin * 10 + pop_bin


class SourcePrecisionEncoder:
    """Smoothed OOF hit rates by source, source-rank, history and popularity."""

    def __init__(self, smoothing=30.0):
        self.smoothing = float(smoothing)
        self.global_rate = 0.0
        self.maps = {}
        self.stability_maps = {}
        self.worst_maps = {}
        self.order_maps = {}

    def fit(self, frame):
        self.global_rate = float(frame.y.mean())
        src = frame.src.to_numpy(np.uint32)
        for label, (source, rank_column) in SOURCE_SPECS.items():
            bit = np.uint32(FT.BIT.get(source, 0))
            active = (src & bit) != 0
            key = _bins(frame, rank_column)
            table = pd.DataFrame({"key": key[active], "y": frame.y.to_numpy(np.float32)[active]})
            grouped = table.groupby("key").y.agg(["sum", "count"])
            rate = (grouped["sum"] + self.smoothing * self.global_rate) / (grouped["count"] + self.smoothing)
            self.maps[label] = rate.to_dict()
            if "eval_fold" in frame and active.any():
                table["fold"] = frame.eval_fold.to_numpy(np.int16)[active]
                by_fold = table.groupby(["fold", "key"]).y.mean().unstack(0)
                self.stability_maps[label] = by_fold.std(1).fillna(0).to_dict()
                self.worst_maps[label] = by_fold.min(1).fillna(self.global_rate).to_dict()
        # Ordering direction and exact distance are learned independently.
        y = frame.y.to_numpy(np.float32)
        folds = frame.get("eval_fold", pd.Series(np.zeros(len(frame), np.int16))).to_numpy(np.int16)
        for column in ORDER_EXACT_COLUMNS:
            if column not in frame:
                continue
            active = frame[column].to_numpy(np.float32) > 0
            if not active.any():
                continue
            key = _bins(frame, "r_order_v4")
            table = pd.DataFrame({"key": key[active], "y": y[active], "fold": folds[active]})
            grouped = table.groupby("key").y.agg(["sum", "count"])
            rate = (grouped["sum"] + self.smoothing * self.global_rate) / (grouped["count"] + self.smoothing)
            by_fold = table.groupby(["fold", "key"]).y.mean().unstack(0)
            self.order_maps[column] = {
                "mean": rate.to_dict(), "std": by_fold.std(1).fillna(0).to_dict(),
                "worst": by_fold.min(1).fillna(self.global_rate).to_dict(),
            }
        return self

    def transform(self, frame):
        src = frame.src.to_numpy(np.uint32)
        result = {}
        for label, (source, rank_column) in SOURCE_SPECS.items():
            bit = np.uint32(FT.BIT.get(source, 0))
            active = (src & bit) != 0
            key = _bins(frame, rank_column)
            values = np.full(len(frame), self.global_rate, np.float32)
            mapping = self.maps.get(label, {})
            if active.any():
                values[active] = np.fromiter(
                    (mapping.get(int(value), self.global_rate) for value in key[active]),
                    np.float32, count=int(active.sum()),
                )
            result[f"oof_precision_{label}"] = values
            stability = self.stability_maps.get(label, {})
            worst = self.worst_maps.get(label, {})
            result[f"oof_stability_{label}"] = np.fromiter(
                (stability.get(int(value), 0.0) for value in key), np.float32, len(key),
            )
            result[f"oof_worst_{label}"] = np.fromiter(
                (worst.get(int(value), self.global_rate) for value in key), np.float32, len(key),
            )
        weighted = np.zeros(len(frame), np.float32)
        for column, maps in self.order_maps.items():
            key = _bins(frame, "r_order_v4")
            raw = frame.get(column, pd.Series(np.zeros(len(frame)))).to_numpy(np.float32)
            mean = np.fromiter((maps["mean"].get(int(v), self.global_rate) for v in key), np.float32, len(key))
            result[f"oof_precision_{column}"] = mean
            result[f"oof_stability_{column}"] = np.fromiter(
                (maps["std"].get(int(v), 0.0) for v in key), np.float32, len(key),
            )
            result[f"oof_worst_{column}"] = np.fromiter(
                (maps["worst"].get(int(v), self.global_rate) for v in key), np.float32, len(key),
            )
            weighted += raw * mean
        result["ordering_oof_weighted"] = weighted
        return result


def meta_matrix(frame, components, encoder):
    groups = _group_ids(frame)
    data = {}
    component_matrix = np.stack(components, axis=1).astype(np.float32)
    for index, name in enumerate(RANKER_NAMES):
        data[f"pred_{name}"] = component_matrix[:, index]
        data[f"rank_{name}"] = _component_rank(groups, component_matrix[:, index])
    data["pred_mean"] = component_matrix.mean(1)
    data["pred_std"] = component_matrix.std(1)
    data["pred_max"] = component_matrix.max(1)
    data["pred_min"] = component_matrix.min(1)
    ranks = np.stack([_component_rank(groups, component_matrix[:, i]) for i in range(4)], 1)
    data["rank_consensus_mean"] = ranks.mean(1)
    data["rank_consensus_std"] = ranks.std(1)
    data["rank_consensus_top20"] = (ranks <= .10).sum(1).astype(np.float32)
    src = frame.src.to_numpy(np.uint32)
    data["src_count"] = np.fromiter((int(value).bit_count() for value in src), np.float32, len(src))
    for label, (source, _) in SOURCE_SPECS.items():
        bit = np.uint32(FT.BIT.get(source, 0))
        data[f"src_{label}"] = ((src & bit) != 0).astype(np.float32)
    for column in RAW_META_COLUMNS:
        if column in frame:
            data[column] = frame[column].to_numpy(np.float32)
        else:
            data[column] = np.zeros(len(frame), np.float32)
    data.update(encoder.transform(frame))
    # Explicit, interpretable interactions inspired by DCN-style crosses.
    def col(name):
        return frame[name].to_numpy(np.float32) if name in frame else np.zeros(len(frame), np.float32)
    data["cross_hist_sources"] = np.log1p(col("v3_hist_len")) * data["src_count"]
    data["cross_pos_verified"] = col("din_sem_margin") * (1.0 + col("u_verified_ratio"))
    data["cross_order_repeat"] = col("ord_repeat_exact") * col("ord_exact_common")
    data["cross_short_long_sem"] = col("din_sem_recent3") * col("din_sem_top5")
    data["cross_profile_life"] = col("z_profile") * col("lc_overlap")
    data["cross_price_brand"] = col("pref_price") * col("pref_store")
    # Candidate-set relative gaps: useful when absolute model scales drift by fold.
    temporary = pd.DataFrame({"g": groups})
    for name, values in (("profile", col("z_profile")), ("ordering", col("z_order_v4")),
                         ("recvae", col("z_recvae")), ("l3q", col("z_l3q"))):
        temporary["v"] = values
        top = temporary.groupby("g", sort=False).v.transform("max").to_numpy(np.float32)
        mean = temporary.groupby("g", sort=False).v.transform("mean").to_numpy(np.float32)
        data[f"relative_{name}_top_gap"] = top - values
        data[f"relative_{name}_mean_gap"] = values - mean
    matrix = pd.DataFrame(data)
    matrix.replace([np.inf, -np.inf], 0, inplace=True); matrix.fillna(0, inplace=True)
    return matrix


def compact_frame(frame, components):
    columns = ["user_id", "item_id", "src", "y"]
    if "eval_fold" in frame:
        columns.append("eval_fold")
    columns += [c for c in RAW_META_COLUMNS if c in frame]
    compact = frame[columns].copy()
    for index, name in enumerate(RANKER_NAMES):
        compact[f"component_{name}"] = components[index]
    return compact


def _repair_compact(frame, fold=None):
    """Upgrade pre-fix shards without regenerating expensive candidates."""
    frame = frame.copy()
    if "eval_fold" not in frame:
        if fold is None:
            raise ValueError("Cannot repair compact cache without its fold id")
        frame["eval_fold"] = np.int16(fold)
    # Old shards retained percentile rank but omitted the raw rank needed by
    # candidate gating.  Recover the original scale from the smallest retained
    # percentile per (fold,user); rank-1 is normally retained by hard sampling.
    group = [frame.eval_fold.to_numpy(), frame.user_id.to_numpy()]
    for rank_column, pct_column in (
        ("r_l3q", "pct_l3q"), ("r_recvae", "pct_recvae"),
        ("r_order_v4", "pct_order_v4"),
    ):
        if rank_column in frame:
            continue
        if pct_column not in frame:
            raise KeyError(f"Legacy cache cannot recover {rank_column}: missing {pct_column}")
        pct = frame[pct_column].to_numpy(np.float32)
        positive = np.where(pct > 0, pct, np.nan)
        minimum = pd.Series(positive).groupby(group, sort=False).transform("min").to_numpy(np.float32)
        recovered = np.rint(pct / np.maximum(minimum, 1e-9)).astype(np.float32)
        recovered[~np.isfinite(recovered)] = 9999
        frame[rank_column] = recovered
    return frame


def _shard_fold(path: Path) -> int:
    name = path.name
    return int(name.split("fold", 1)[1].split("_", 1)[0])


def _assemble_shards(shards, save=True):
    """Repair and assemble existing shards with one preallocated copy."""
    lengths = []
    for path in shards:
        lengths.append(len(pd.read_pickle(path)))
    first = _repair_compact(pd.read_pickle(shards[0]), _shard_fold(shards[0]))
    total = int(sum(lengths))
    arrays = {column: np.empty(total, dtype=first[column].dtype) for column in first.columns}
    del first
    cursor = 0
    for number, (shard, length) in enumerate(zip(shards, lengths), 1):
        part = _repair_compact(pd.read_pickle(shard), _shard_fold(shard))
        end = cursor + length
        for column, values in arrays.items():
            values[cursor:end] = part[column].to_numpy(copy=False)
        cursor = end; del part
        if number % 25 == 0 or number == len(shards):
            log(f"[meta-repair] shard={number}/{len(shards)} rows={cursor:,}/{total:,}")
        release()
    result = pd.DataFrame(arrays, copy=False)
    if save:
        pd.to_pickle(result, META_DATA_CACHE)
        log(f"[meta-repair] saved={META_DATA_CACHE} rows={len(result):,}")
    return result


def components_from_compact(frame):
    return tuple(frame[f"component_{name}"].to_numpy(np.float32) for name in RANKER_NAMES)


def _hash_uniform(users, items):
    value = (users.astype(np.uint64) * np.uint64(0x9E3779B185EBCA87)) ^ items.astype(np.uint64)
    value ^= value >> np.uint64(30); value *= np.uint64(0xBF58476D1CE4E5B9)
    value ^= value >> np.uint64(27)
    return (value & np.uint64((1 << 53) - 1)).astype(np.float64) / float(1 << 53)


def hard_negative_sample(frame, components, hard_count, random_count):
    base = np.stack(components, axis=1) @ BASE_WEIGHTS
    groups = _group_ids(frame)
    rank = pd.Series(base).groupby(groups, sort=False).rank(ascending=False, method="first").to_numpy()
    group_size = pd.Series(groups).groupby(groups, sort=False).transform("size").to_numpy(np.float32)
    random_keep = _hash_uniform(frame.user_id.to_numpy(), frame.item_id.to_numpy()) < (
        random_count / np.maximum(group_size, 1)
    )
    positive = frame.y.to_numpy() == 1
    keep = positive | (rank <= hard_count) | random_keep
    return np.flatnonzero(keep)


def train_meta_model(name, frame, components, encoder, args, save=False):
    selected = hard_negative_sample(frame, components, args.meta_hard_negatives, args.meta_random_negatives)
    features = meta_matrix(frame.iloc[selected].reset_index(drop=True),
                           tuple(value[selected] for value in components), encoder)
    labels = frame.y.to_numpy(np.float32)[selected]
    users = frame.user_id.to_numpy(np.int32)[selected]
    valid = (users * 2654435761 % 10) == 0
    train = xgb.DMatrix(features.loc[~valid].to_numpy(np.float32), label=labels[~valid], feature_names=list(features.columns))
    validation = xgb.DMatrix(features.loc[valid].to_numpy(np.float32), label=labels[valid], feature_names=list(features.columns))
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "tree_method": "hist", "device": "cuda" if torch.cuda.is_available() else "cpu",
        "max_depth": 7, "eta": .045, "min_child_weight": 20,
        "subsample": .85, "colsample_bytree": .90, "max_bin": 128,
        "lambda": 4.0, "alpha": .2, "seed": 42,
    }
    model = xgb.train(
        params, train, args.meta_rounds, evals=[(validation, "valid")],
        early_stopping_rounds=args.meta_early_stop, verbose_eval=50,
    )
    trees = model.best_iteration + 1
    log(f"[meta-train] name={name} rows={len(selected):,} features={features.shape[1]} trees={trees}")
    if save:
        model.save_model(META_MODEL_PATH); META_TREES_PATH.write_text(str(trees))
        META_COLUMNS_PATH.write_text(json.dumps(list(features.columns), indent=2))
        with ENCODER_PATH.open("wb") as handle:
            pickle.dump(encoder, handle)
    del train, validation, features
    release()
    return model, trees


def predict_meta(model, trees, frame, components, encoder, columns, chunk=500_000):
    result = np.empty(len(frame), np.float32)
    for start in range(0, len(frame), chunk):
        end = min(start + chunk, len(frame))
        part = frame.iloc[start:end].reset_index(drop=True)
        matrix = meta_matrix(part, tuple(value[start:end] for value in components), encoder)
        matrix = matrix.reindex(columns=columns, fill_value=0)
        result[start:end] = model.predict(
            xgb.DMatrix(matrix.to_numpy(np.float32), feature_names=list(matrix.columns)),
            iteration_range=(0, trees),
        )
    return result


def _candidate_keep(frame, l3_k, rec_k, order_k):
    src = frame.src.to_numpy(np.uint32)
    keep = np.ones(len(frame), bool)
    for sources, rank_column, k in (
        (("l3q_100",), "r_l3q", l3_k),
        (("recvae_50", "recvae_100"), "r_recvae", rec_k),
        (("ordering_v4_100",), "r_order_v4", order_k),
    ):
        family = np.uint32(sum(FT.BIT[source] for source in sources))
        active = (src & family) != 0
        supported_elsewhere = (src & np.uint32(0xFFFFFFFF ^ int(family))) != 0
        rank = frame[rank_column].to_numpy(np.float32)
        keep &= ~active | supported_elsewhere | (rank <= k)
    return keep


def evaluate_folds(frame, score, full, users, mask=None):
    """Aggregate Recall correctly across independent validation folds."""
    if mask is None:
        mask = np.ones(len(frame), bool)
    hit_sum = denominator_sum = 0.0
    for fold in EVAL_FOLDS:
        fold_mask = mask & (frame.eval_fold.to_numpy() == fold)
        selected = frame.loc[fold_mask]
        _, validation = split_per_user(full, seed=fold)
        truth_all = gt_from_df(validation)
        truth = {int(user): truth_all.get(int(user), set()) for user in users}
        hits = SL.hits(
            selected.user_id.to_numpy(), selected.item_id.to_numpy(),
            score[fold_mask], truth, users,
        )
        denominator = np.array(
            [min(len(truth.get(int(user), ())), K) for user in users], np.float64,
        )
        hit_sum += float(hits.sum()); denominator_sum += float(denominator.sum())
        del validation, truth_all, truth
    return float(hit_sum / max(denominator_sum, 1))


def collect_local(models_a, models_b, features, cat_features, args):
    """Collect hard-negative OOF rows from both A->B and B->A directions."""
    if META_DATA_CACHE.exists() and not args.rebuild_local_cache:
        cached = pd.read_pickle(META_DATA_CACHE)
        required = {"eval_fold", "r_l3q", "r_recvae", "r_order_v4"}
        if required.issubset(cached.columns):
            log(f"[meta-cache] loaded={META_DATA_CACHE} rows={len(cached):,}")
            return cached
        del cached
    META_SHARDS.mkdir(parents=True, exist_ok=True)
    halves = V3.V2.fixed_halves()
    expected = [
        META_SHARDS / f"fold{fold}_side{side}_chunk{chunk:04d}.pkl"
        for fold in args.meta_folds for side, users in enumerate(halves)
        for chunk in range(int(np.ceil(len(users) / args.user_chunk)))
    ]
    if not args.rebuild_local_cache and expected and all(path.exists() for path in expected):
        log(f"[meta-repair] reusing {len(expected)} complete legacy shards")
        return _assemble_shards(expected, save=True)
    full = load_train(); users_a, users_b = V3.V2.fixed_halves()
    metadata = FT.load_M(); assets = V4._BaseFreedomAssets(); shards = []; lengths = []
    for fold in args.meta_folds:
        history, validation = split_per_user(full, seed=fold)
        freedom = _base_fold_embedding(fold, full, assets)
        sx = simplex_bundle(fold, history, args)
        context = build_context(history, metadata, freedom, sx, args)
        for side, (side_users, models) in enumerate(((users_a, models_b), (users_b, models_a))):
            chunks = int(np.ceil(len(side_users) / args.user_chunk))
            for chunk_id, chunk_users in V3.user_chunks(side_users, args.user_chunk):
                shard = META_SHARDS / f"fold{fold}_side{side}_chunk{chunk_id:04d}.pkl"
                if shard.exists() and not args.rebuild_local_cache:
                    cached = pd.read_pickle(shard)
                    shards.append(shard); lengths.append(len(cached))
                    log(
                        f"[meta-cache] reuse fold={fold} side={side} "
                        f"chunk={chunk_id + 1}/{chunks} rows={len(cached):,}"
                    )
                    del cached
                    continue
                frame = build_frame(context, chunk_users, validation)
                frame["eval_fold"] = fold
                components = predict_components(
                    frame, models, features, cat_features,
                    args.negative_rate, args.cat_negative_keep, args.mlp_negative_keep,
                )
                compact = compact_frame(frame, components)
                compact["eval_fold"] = fold
                compact_components = components_from_compact(compact)
                selected = hard_negative_sample(
                    compact, compact_components,
                    args.meta_hard_negatives, args.meta_random_negatives,
                )
                selected_frame = compact.iloc[selected].reset_index(drop=True)
                pd.to_pickle(selected_frame, shard)
                shards.append(shard); lengths.append(len(selected_frame))
                log(
                    f"[meta-cache] fold={fold} direction={'B->A' if side == 0 else 'A->B'} "
                    f"chunk={chunk_id + 1}/{chunks} rows={len(compact):,}->{len(selected):,}"
                )
                del frame, compact, compact_components, selected, selected_frame, components; release()
        del context, sx, freedom, history, validation; release()
    assets.close()
    result = _assemble_shards(shards, save=True)
    log(f"[meta-cache] assembled-shards={len(shards)} rows={len(result):,}")
    return result


def family_masks():
    families = {
        "expanded": tuple(name for name, *_ in FT.SOURCES),
        "collaborative": ("rp3_150", "ease_150", "bpr_100", "gfcf_100", "ials_100", "uknn_50"),
        "content": ("l3q_100", "freedom_50", "st_100", "lsa_100"),
        "latent": ("vae_100", "recvae_100", "simplex_50"),
        "ordering": ("ordering_v4_100", "ord_30", "sd_50"),
    }
    return {
        label: int(sum(FT.BIT[name] for name in names if name in FT.BIT))
        for label, names in families.items()
    }


def _user_partition(users):
    return ((np.asarray(users, np.int64) * 2654435761) % 2).astype(np.int8)


def stream_local_evaluation(models_a, models_b, features, cat_features,
                            cross_bundles, cross_encoders, args):
    """Regenerate complete candidate sets and evaluate cross-fitted models."""
    full = load_train(); users_a, users_b = V3.V2.fixed_halves()
    metadata = FT.load_M(); assets = V4._BaseFreedomAssets()
    grid = [
        (int(l3), int(rec), int(order))
        for l3 in args.l3_grid for rec in args.recvae_grid for order in args.ordering_grid
    ]
    hits = {setting: 0.0 for setting in grid}
    denominator = fallback_hits = 0.0
    for fold in args.meta_folds:
        history, validation = split_per_user(full, seed=fold)
        truth = gt_from_df(validation)
        freedom = _base_fold_embedding(fold, full, assets)
        sx = simplex_bundle(fold, history, args)
        context = build_context(history, metadata, freedom, sx, args)
        for side, (side_users, models) in enumerate(((users_a, models_b), (users_b, models_a))):
            chunks = int(np.ceil(len(side_users) / args.user_chunk))
            for chunk_id, chunk_users in V3.user_chunks(side_users, args.user_chunk):
                frame = build_frame(context, chunk_users, validation)
                frame["eval_fold"] = fold
                components = predict_components(
                    frame, models, features, cat_features,
                    args.negative_rate, args.cat_negative_keep, args.mlp_negative_keep,
                )
                score = np.empty(len(frame), np.float32)
                row_partition = _user_partition(frame.user_id.to_numpy())
                for target in (0, 1):
                    mask = row_partition == target
                    if not mask.any():
                        continue
                    part = frame.loc[mask].reset_index(drop=True)
                    part_components = tuple(values[mask] for values in components)
                    base = meta_matrix(part, part_components, cross_encoders[target])
                    score[mask] = cross_bundles[target].predict(
                        base, part.src.to_numpy(np.uint32), _group_ids(part),
                    )
                fallback = np.stack(components, axis=1) @ BASE_WEIGHTS
                fallback_hits += SL.hits(
                    frame.user_id.to_numpy(), frame.item_id.to_numpy(),
                    fallback, truth, chunk_users,
                ).sum()
                denominator += sum(min(len(truth.get(int(user), ())), K) for user in chunk_users)
                for setting in grid:
                    keep = _candidate_keep(frame, *setting)
                    selected = frame.loc[keep]
                    hits[setting] += SL.hits(
                        selected.user_id.to_numpy(), selected.item_id.to_numpy(),
                        score[keep], truth, chunk_users,
                    ).sum()
                log(
                    f"[local-stream] fold={fold} direction={'B->A' if side == 0 else 'A->B'} "
                    f"chunk={chunk_id + 1}/{chunks}"
                )
                del frame, components, score, fallback; release()
        del context, sx, freedom, history, validation, truth; release()
    assets.close()
    recalls = {setting: float(value / max(denominator, 1)) for setting, value in hits.items()}
    for setting, recall in recalls.items():
        log(
            f"[candidate-gate] l3={setting[0]} recvae={setting[1]} "
            f"ordering={setting[2]} Recall@20={recall:.5f}"
        )
    return float(fallback_hits / max(denominator, 1)), recalls


def _cached_true_recall(frame, score, args):
    """Comparable diagnostic on repaired OOF rows using real fold denominators."""
    full = load_train(); hit_sum = denominator = 0.0
    for fold in args.meta_folds:
        mask = frame.eval_fold.to_numpy(np.int16) == int(fold)
        part = frame.loc[mask]
        _, validation = split_per_user(full, seed=int(fold))
        truth = gt_from_df(validation); users = np.sort(part.user_id.unique())
        hit_sum += SL.hits(
            part.user_id.to_numpy(), part.item_id.to_numpy(), score[mask], truth, users,
        ).sum()
        denominator += sum(min(len(truth.get(int(user), ())), K) for user in users)
        del validation, truth, part
    return float(hit_sum / max(denominator, 1))


def diagnose_cached_ranker(data, components, cross_bundles, cross_encoders, args):
    """Separate candidate ceiling, old-ranker quality and advanced-ranker quality."""
    fallback = np.stack(components, axis=1) @ BASE_WEIGHTS
    advanced = np.empty(len(data), np.float32)
    partition = _user_partition(data.user_id.to_numpy())
    chunk = 200_000
    for target in (0, 1):
        rows = np.flatnonzero(partition == target)
        for start in range(0, len(rows), chunk):
            selected = rows[start:start + chunk]
            part = data.iloc[selected].reset_index(drop=True)
            part_components = tuple(value[selected] for value in components)
            base = meta_matrix(part, part_components, cross_encoders[target])
            advanced[selected] = cross_bundles[target].predict(
                base, part.src.to_numpy(np.uint32), _group_ids(part),
            )
            del part, part_components, base; release()
    labels = data.y.to_numpy(np.float32)
    ceiling = _cached_true_recall(data, labels * 2.0, args)
    fallback_recall = _cached_true_recall(data, fallback, args)
    advanced_recall = _cached_true_recall(data, advanced, args)
    log(
        f"[ranker-diagnosis] candidate_ceiling={ceiling:.5f} "
        f"fallback={fallback_recall:.5f} advanced={advanced_recall:.5f}"
    )
    if advanced_recall + .001 < fallback_recall:
        log("[ranker-diagnosis] cause=advanced-ranker; it underperforms the V3 fallback on the same candidates")
    elif ceiling < .10:
        log("[ranker-diagnosis] cause=candidate-coverage; too few validation positives reach the cache")
    else:
        log("[ranker-diagnosis] cause=mixed-or-full-candidate distribution shift")
    del fallback, advanced, partition, labels
    release()
    return fallback_recall, advanced_recall, ceiling


def local_search(models_a, models_b, features, cat_features, args):
    data = collect_local(models_a, models_b, features, cat_features, args)
    components = components_from_compact(data)
    users = np.sort(data.user_id.unique())
    partitions = _user_partition(users)
    user_groups = (users[partitions == 0], users[partitions == 1])
    cross_bundles, cross_encoders = {}, {}
    masks = family_masks()
    for target in (0, 1):
        train_users = user_groups[1 - target]
        train_mask = np.isin(data.user_id.to_numpy(), train_users)
        train_frame = data.loc[train_mask].reset_index(drop=True)
        train_components = tuple(value[train_mask] for value in components)
        encoder = SourcePrecisionEncoder(args.precision_smoothing).fit(train_frame)
        base = meta_matrix(train_frame, train_components, encoder)
        cross_bundles[target] = train_bundle(
            train_frame, base, masks, args,
        )
        cross_encoders[target] = encoder
        log(f"[crossfit] target_partition={target} train_rows={len(train_frame):,}")
        del train_frame, train_components, base; release()

    diagnostic = diagnose_cached_ranker(
        data, components, cross_bundles, cross_encoders, args,
    )
    if args.resume_candidate_k is not None:
        best_setting = tuple(map(int, args.resume_candidate_k))
        fallback_recall, best_recall = diagnostic[0], diagnostic[1]
        log(
            f"[local-resume] skip 6-fold stream; reuse candidate setting "
            f"L3AE={best_setting[0]} RecVAE={best_setting[1]} Ordering={best_setting[2]}"
        )
    else:
        fallback_recall, recalls = stream_local_evaluation(
            models_a, models_b, features, cat_features,
            cross_bundles, cross_encoders, args,
        )
        best_setting, best_recall = max(recalls.items(), key=lambda pair: pair[1])
    l3_k, rec_k, order_k = best_setting
    keep = _candidate_keep(data, l3_k, rec_k, order_k)
    final_frame = data.loc[keep].reset_index(drop=True)
    final_components = tuple(value[keep] for value in components)
    encoder = SourcePrecisionEncoder(args.precision_smoothing).fit(final_frame)
    base = meta_matrix(final_frame, final_components, encoder)
    bundle = train_bundle(final_frame, base, masks, args, save_dir=ADVANCED_DIR)

    global _ADVANCED_BUNDLE, _PRECISION_ENCODER
    _ADVANCED_BUNDLE, _PRECISION_ENCODER = bundle, encoder
    with ENCODER_PATH.open("wb") as handle:
        pickle.dump(encoder, handle)
    policy = {
        "pipeline": "Interacted Ranker v5 advanced",
        "base_rankers": list(RANKER_NAMES),
        "fallback_weights": BASE_WEIGHTS.tolist(),
        # Retain V3's policy keys because its memory-safe Q/P orchestration
        # evaluates these arguments before dispatching to V5.blend().
        "global_weights": BASE_WEIGHTS.tolist(),
        "use_dynamic": False,
        "fallback_recall20": fallback_recall,
        "crossfit_advanced_recall20": best_recall,
        "candidate_k": {"l3q": l3_k, "recvae": rec_k, "ordering": order_k},
        "advanced_model": str(ADVANCED_DIR),
        "source_precision": str(ENCODER_PATH),
        "oof": "A->B and B->A; user-cross-fitted",
        "ranker": "source experts + expanded XGBoost/MLP + stage2 hard negatives + Top100 context transformer",
        "sean_v10": "life/text-behavior/rating-conditioned-EASE + direct expanded MLP",
        "selection": "advanced V5 always; no fallback-to-old-model",
        "qp": {"mode": "adaptive", "base_p_weight": .50, "clip": [.25, .80]},
    }
    POLICY_PATH.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    configure_sources(FT, rec_k, order_k, l3_k)
    log(f"[validation] V5 fallback={fallback_recall:.5f} advanced-crossfit={best_recall:.5f}")
    log(f"[candidate-policy] L3AE={l3_k} RecVAE={rec_k} Ordering={order_k}")
    return best_recall, policy


def load_meta_artifacts(policy):
    global _ADVANCED_BUNDLE, _PRECISION_ENCODER
    if not (ADVANCED_DIR / "advanced.json").exists() or not ENCODER_PATH.exists():
        raise FileNotFoundError("Run V5 with --mode local or --mode all before final prediction")
    with ENCODER_PATH.open("rb") as handle:
        _PRECISION_ENCODER = pickle.load(handle)
    _ADVANCED_BUNDLE = load_bundle(ADVANCED_DIR, _ARGS)
    k = policy["candidate_k"]
    configure_sources(FT, int(k["recvae"]), int(k["ordering"]), int(k["l3q"]))


def blend(frame, components, _weights=None, dynamic=False):
    if _ADVANCED_BUNDLE is None:
        return (np.stack(components, axis=1) @ BASE_WEIGHTS).astype(np.float32)
    base = meta_matrix(frame, components, _PRECISION_ENCODER)
    return _ADVANCED_BUNDLE.predict(
        base, frame.src.to_numpy(np.uint32), _group_ids(frame),
    )


def install_final_hooks(args):
    V3.CACHE = CACHE; V3.PREDICTIONS = PREDICTIONS
    V3.prediction_path = prediction_path
    V3.simplex_bundle = simplex_bundle
    V3.build_context = build_context; V3.build_base_frame = build_base_frame
    V3.finish_frame = finish_frame; V3.build_frame = build_frame
    V3.predict_components = predict_components; V3.blend = blend
    # V5 deliberately returns to V3 text+attribute FREEDOM.
    V3.V2.FreedomAssets = V4._BaseFreedomAssets
    V3.V2.fold_embedding = _base_fold_embedding
    V3.V2.full_embedding = _base_full_embedding


def setup(args):
    global _V5_BUILDER
    for path in (CACHE, MODELS, PREDICTIONS, META_SHARDS):
        path.mkdir(parents=True, exist_ok=True)
    # V4 pruned nested V3 source bits.  Restore the exact V3 source table so
    # its checkpoints receive the same src encoding, then append V4/V5 sources
    # without pruning.  Nested top-k sources do not add duplicate rows.
    FT.SOURCES[:] = list(V3_SOURCE_ROWS)
    FT.BIT.clear(); FT.BIT.update(V3_SOURCE_BITS)
    base_v4_builder = V4.make_v4_builder(FT, V3.EnhancedBuilder, contribution_prune=False)
    configure_sources(FT, args.recvae_k, args.ordering_k, args.l3_k)
    _V5_BUILDER = make_v5_builder(FT, base_v4_builder)
    log("[policy-v5] base=V3 checkpoints; new=L3AE-Qwen+RecVAE+exact-Ordering")
    log("[policy-v5] OOF=A->B+B->A folds=42/1/2/3/4/5")
    log("[policy-v5] experts=expanded-XGB+expanded-MLP+collab/content/latent/ordering")
    log("[policy-v5] SeanV10=life+gift/size+variant/dept+positive/negative-EASE")
    log("[policy-v5] profile=verified/helpful positive + negative + recent3/5/10 + conditional-pop")
    log("[policy-v5] reliability=source/rank/history/pop precision + fold stability + signed Ordering")
    log("[policy-v5] objective=Recall@20 row weights + relative/cross candidate features")
    log("[policy-v5] ranker=stage2-hard-negative gate + DIN features + Top100 context transformer")
    log("[policy-v5] removed=LambdaRank,image-FREEDOM; final Q/P=V3 adaptive")


def preflight(args):
    """Fail before any long training when an imported pipeline API drifted."""
    required = {
        "base_fold_embedding": _base_fold_embedding,
        "base_full_embedding": _base_full_embedding,
        "BaseFreedomAssets": V4._BaseFreedomAssets,
        "ensure_recvae": V4.ensure_recvae,
        "recvae_path": V4.recvae_path,
        "StrongOrderingPack": V4.StrongOrderingPack,
        "V3.train_side": _v3_train_side,
        "V3.predict_components": _v3_predict_components,
    }
    broken = [name for name, value in required.items() if not callable(value)]
    if broken:
        raise RuntimeError("V5 preflight failed; non-callable API: " + ", ".join(broken))
    expected_sources = {"l3q_100", "profile_100", "recvae_100", "ordering_v4_100"}
    missing = expected_sources.difference(FT.BIT)
    if missing:
        raise RuntimeError("V5 preflight failed; missing candidate sources: " + ", ".join(sorted(missing)))
    if len(FT.SOURCES) > 31:
        raise RuntimeError(f"V5 preflight failed; {len(FT.SOURCES)} source bits exceed uint32")
    log(
        f"[preflight] APIs=ok sources={len(FT.SOURCES)} cache={META_SHARDS.name} "
        f"batch=192 memory_limit={args.memory_limit_gb:.1f}GiB"
    )


def deep_preflight(args):
    """Exercise the real first candidate/feature chunk before long ranker work."""
    if DEEP_PREFLIGHT_MARKER.exists():
        log(f"[deep-preflight] reuse={DEEP_PREFLIGHT_MARKER.name}")
        return
    fold = int(args.meta_folds[0])
    full = load_train(); history, validation = split_per_user(full, seed=fold)
    metadata = FT.load_M(); assets = V4._BaseFreedomAssets()
    freedom = _base_fold_embedding(fold, full, assets)
    sx = simplex_bundle(fold, history, args)
    context = build_context(history, metadata, freedom, sx, args)
    probe_user = int(V3.V2.fixed_halves()[0][0])
    frame = build_frame(context, np.array([probe_user], np.int32), validation)
    required = {
        "s_profile", "r_profile", "s_pos_weighted", "s_neg_avoid",
        "s_recent3", "s_recent5", "s_recent10", "s_cond_pop",
        "din_sem_recent3", "candidate_source_count",
    }
    missing = required.difference(frame.columns)
    if missing or frame.empty:
        raise RuntimeError(
            "V5 deep preflight failed; " +
            ("empty frame" if frame.empty else "missing columns: " + ", ".join(sorted(missing)))
        )
    if not np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy(np.float32)).all():
        raise RuntimeError("V5 deep preflight failed; non-finite numeric candidate feature")
    DEEP_PREFLIGHT_MARKER.write_text(
        json.dumps({"fold": fold, "user": probe_user, "rows": len(frame), "columns": frame.shape[1]}),
        encoding="utf-8",
    )
    log(f"[deep-preflight] ok fold={fold} user={probe_user} rows={len(frame):,} columns={frame.shape[1]}")
    del frame, context, sx, freedom, assets, metadata, validation, history, full
    release()


def parse_args():
    parser = argparse.ArgumentParser(description="Interacted Ranker v5")
    parser.add_argument("--mode", choices=("local", "final", "all", "merge"), default="all")
    parser.add_argument("--p-folds", type=int, nargs="+", default=list(DEFAULT_P_FOLDS))
    parser.add_argument("--negative-rate", type=float, default=.20)
    parser.add_argument("--qp-mode", choices=("fixed", "adaptive"), default="adaptive")
    parser.add_argument("--p-weight", type=float, default=.50)
    parser.add_argument("--cat-negative-keep", type=float, default=.50)
    parser.add_argument("--mlp-negative-keep", type=float, default=.50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--cat-seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--dcn-epochs", type=int, default=6)
    parser.add_argument("--review-features", type=int, default=30000)
    parser.add_argument("--simplex-dim", type=int, default=64)
    parser.add_argument("--simplex-history", type=int, default=100)
    parser.add_argument("--simplex-negatives", type=int, default=100)
    parser.add_argument("--simplex-epochs", type=int, default=40)
    parser.add_argument("--recvae-hidden", type=int, default=600)
    parser.add_argument("--recvae-latent", type=int, default=200)
    parser.add_argument("--recvae-dropout", type=float, default=.5)
    parser.add_argument("--recvae-epochs", type=int, default=20)
    parser.add_argument("--recvae-batch", type=int, default=256)
    parser.add_argument("--recvae-lr", type=float, default=5e-4)
    parser.add_argument("--recvae-beta", type=float, default=.01)
    parser.add_argument("--recvae-gamma", type=float, default=.005)
    parser.add_argument("--l3-k", type=int, default=100)
    parser.add_argument("--recvae-k", type=int, default=100)
    parser.add_argument("--ordering-k", type=int, default=100)
    parser.add_argument("--l3-grid", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--recvae-grid", type=int, nargs="+", default=[10, 30, 50, 100])
    parser.add_argument("--ordering-grid", type=int, nargs="+", default=[10, 30, 50, 100])
    parser.add_argument("--l3-lam", type=float, default=500.0)
    parser.add_argument("--l3-lam-f", type=float, default=3.0)
    parser.add_argument("--l3-gamma", type=float, default=300.0)
    parser.add_argument("--qwen-batch", type=int, default=8)
    parser.add_argument("--din-dimensions", type=int, default=128)
    parser.add_argument("--meta-folds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5])
    parser.add_argument("--meta-hard-negatives", type=int, default=35)
    parser.add_argument("--meta-random-negatives", type=int, default=5)
    parser.add_argument("--meta-rounds", type=int, default=1800)
    parser.add_argument("--expert-rounds", type=int, default=1200)
    parser.add_argument("--meta-early-stop", type=int, default=120)
    parser.add_argument("--precision-smoothing", type=float, default=30.0)
    parser.add_argument("--expanded-mlp-epochs", type=int, default=12)
    parser.add_argument("--expanded-mlp-batch", type=int, default=4096)
    parser.add_argument("--expanded-mlp-lr", type=float, default=8e-4)
    parser.add_argument("--expanded-mlp-patience", type=int, default=3)
    parser.add_argument("--stage2-hard", type=int, default=20)
    parser.add_argument("--stage2-semi", type=int, default=60)
    parser.add_argument("--stage2-random-rate", type=float, default=.05)
    parser.add_argument("--context-max-groups", type=int, default=10000)
    parser.add_argument("--context-dim", type=int, default=64)
    parser.add_argument("--context-heads", type=int, default=4)
    parser.add_argument("--context-layers", type=int, default=2)
    parser.add_argument("--context-dropout", type=float, default=.15)
    parser.add_argument("--context-epochs", type=int, default=4)
    parser.add_argument("--context-batch", type=int, default=16)
    parser.add_argument("--context-lr", type=float, default=2e-4)
    parser.add_argument("--context-residual-scale", type=float, default=.35)
    parser.add_argument("--user-chunk", type=int, default=250)
    parser.add_argument("--memory-limit-gb", type=float, default=24.0)
    parser.add_argument("--rebuild-local-cache", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--resume-candidate-k", type=int, nargs=3, metavar=("L3", "RECVAE", "ORDERING"),
        help="Reuse a completed candidate-grid result and skip expensive local streaming",
    )
    parser.add_argument("--submission-name", default="zobbo0408_interacted_ranker_v5")
    return parser.parse_args()


def main():
    global _ARGS
    args = parse_args(); _ARGS = args; setup(args); preflight(args)

    if args.mode == "merge":
        memory_safe_cached_submission(args)
        return

    if args.mode in ("local", "all"):
        deep_preflight(args)
        if args.preflight_only:
            log("[preflight-only] completed; long training was not started")
            return

    # Load the already trained V3 rankers before replacing V3 inference hooks.
    features, cat_features = _v3_feature_list()
    models_a = _v3_train_side(0, features, cat_features, args)
    models_b = _v3_train_side(1, features, cat_features, args)
    validation = None
    if args.mode in ("local", "all"):
        validation, policy = local_search(models_a, models_b, features, cat_features, args)
    else:
        if not POLICY_PATH.exists():
            raise FileNotFoundError("V5 policy missing; run --mode local first")
        policy = json.loads(POLICY_PATH.read_text())
        load_meta_artifacts(policy)
    if args.mode == "local":
        return

    if _ADVANCED_BUNDLE is None:
        load_meta_artifacts(policy)
    install_final_hooks(args)
    submission = final_submission_memory_safe(
        models_a, models_b, features, cat_features, policy, args,
    )
    (CACHE / "run_metadata.json").write_text(json.dumps({
        "pipeline": "Interacted Ranker v5",
        "validation_recall20": validation,
        "submission": str(submission),
        "policy": policy,
        "arguments": vars(args),
        "team_reuse": "KwonYeongHun V12 L3AE-Qwen idea; zobbo0408 V3 base rankers",
    }, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
