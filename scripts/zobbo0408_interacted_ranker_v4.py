"""Interacted Ranker v4.

V3 is retained as the stable backbone.  V4 adds:
  * exact signed-distance Ordering candidates/features learned in 32 OOF folds;
  * parallel Mult-VAE and RecVAE candidate generation with explicit ablations;
  * image-inclusive FREEDOM using only image URLs supplied by the competition;
  * a LambdaRank listwise component blended with XGBoost/MLP/DCN-V2/CatBoost;
  * contribution-based removal of redundant nested/low-delta candidate sources;
  * V3's leaderboard-validated user-adaptive Q/P final blend.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import zobbo0408_interacted_ranker_v3 as V3  # noqa: E402
from zobbo0408_v3_features import OrderingPack, ReviewPreferencePack  # noqa: E402
from zobbo0408_v4_features import (  # noqa: E402
    RecVAEConfig, StrongOrderingPack, ensure_recvae, make_v4_builder,
)

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FT, R, E15, NN, SL = V3.FT, V3.R, V3.E15, V3.NN, V3.SL
V2 = V3.V2

FOLDS = V3.FOLDS
EVAL_FOLDS = V3.EVAL_FOLDS
DEFAULT_P_FOLDS = V3.DEFAULT_P_FOLDS
VAL_SEED = V3.VAL_SEED

CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v4"
SAMPLES = CACHE / "samples"
MODELS = CACHE / "models"
SIMPLEX = CACHE / "simplex"
RECVAE = CACHE / "recvae"
FREEDOM_MM = CACHE / "freedom_image"
PREDICTIONS = CACHE / "predictions"
REFERENCE = CACHE / "qmap_reference.pkl"
POLICY_PATH = CACHE / "blend_policy.json"
META_PATH = CACHE / "run_metadata.json"

# Preserve V3 callables before installing V4 hooks.
_v3_simplex_bundle = V3.simplex_bundle
_v3_predict_components = V3.predict_components
_v3_train_side = V3.train_side
_BaseFreedomAssets = V2.FreedomAssets
_CURRENT_FOLD: int | str | None = None
_ACTIVE_ARGS = None


def log(message):
    print(message, flush=True)


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sample_path(fold, side):
    return SAMPLES / f"fold{fold}_{'AB'[side]}_sub.pkl"


def simplex_path(fold):
    return SIMPLEX / f"simplex_o{fold}.pt"


def prediction_path(kind, fold):
    return PREDICTIONS / f"{kind}_{fold}.pkl"


def _read_sorted_prediction(path):
    """Read one narrow prediction frame and return unique sorted arrays."""
    frame = pd.read_pickle(path)
    keys = frame.index.to_numpy(np.int64, copy=True)
    values = frame["pred"].to_numpy(np.float32, copy=True)
    del frame
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    del order
    if len(keys) > 1 and np.any(keys[1:] == keys[:-1]):
        raise ValueError(f"Duplicate prediction keys in {path}")
    log(f"[merge-read] {Path(path).name} rows={len(keys):,}")
    return keys, values


def memory_safe_average_p(paths):
    """Outer-average P predictions without constructing an 8-column frame.

    The former pandas concat held all eight 30M-row frames plus their joined
    copies and reached ~30GB RSS.  This implementation keeps only one incoming
    file and three accumulator arrays (sum, squared sum, count).
    """
    acc_keys = total = total_sq = count = None
    for number, path in enumerate(paths, 1):
        keys, values = _read_sorted_prediction(path)
        if acc_keys is None:
            acc_keys = keys
            total = values.copy()
            total_sq = values * values
            count = np.ones(len(values), np.uint8)
        else:
            union = np.union1d(acc_keys, keys)
            new_total = np.zeros(len(union), np.float32)
            new_total_sq = np.zeros(len(union), np.float32)
            new_count = np.zeros(len(union), np.uint8)
            old_position = np.searchsorted(union, acc_keys)
            new_total[old_position] = total
            new_total_sq[old_position] = total_sq
            new_count[old_position] = count
            del old_position, acc_keys, total, total_sq, count
            position = np.searchsorted(union, keys)
            new_total[position] += values
            new_total_sq[position] += values * values
            new_count[position] += 1
            del position, keys, values
            acc_keys, total, total_sq, count = union, new_total, new_total_sq, new_count
        log(f"[merge-P] file={number}/{len(paths)} union_rows={len(acc_keys):,}")
        release()
    mean = total / np.maximum(count, 1)
    std = np.zeros(len(mean), np.float32)
    multiple = count > 1
    variance = (
        total_sq[multiple] - total[multiple] * total[multiple] / count[multiple]
    ) / (count[multiple] - 1)
    std[multiple] = np.sqrt(np.maximum(variance, 0)).astype(np.float32)
    del total, total_sq, count, multiple, variance
    release()
    return acc_keys, mean.astype(np.float32, copy=False), std


def memory_safe_cached_submission(args):
    """Create the V4 submission only from completed Q/P caches."""
    q_path = prediction_path("Q", "test")
    p_paths = [prediction_path("P", fold) for fold in args.p_folds]
    missing = [path for path in (q_path, *p_paths) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing cached prediction(s): " + ", ".join(map(str, missing)))

    p_keys, p_values, p_std = memory_safe_average_p(p_paths)
    q_keys, q_values = _read_sorted_prediction(q_path)
    keys = np.union1d(q_keys, p_keys)
    q_full = np.zeros(len(keys), np.float32)
    p_full = np.zeros(len(keys), np.float32)
    std_full = np.zeros(len(keys), np.float32)
    q_position = np.searchsorted(keys, q_keys)
    q_full[q_position] = q_values
    del q_position, q_keys, q_values
    p_position = np.searchsorted(keys, p_keys)
    p_full[p_position] = p_values
    std_full[p_position] = p_std
    del p_position, p_keys, p_values, p_std
    release()

    users = (keys // 100000).astype(np.int32)
    items = (keys % 100000).astype(np.int32)
    del keys
    full = load_train()
    if args.qp_mode == "fixed":
        p_weight = float(np.clip(args.p_weight, 0, 1))
        score = ((1 - p_weight) * q_full + p_weight * p_full).astype(np.float32)
        log(f"[Q/P-policy] fixed Q={1-p_weight:.2f} P={p_weight:.2f}")
    else:
        counts = np.bincount(full.user_id, minlength=36043).astype(np.float32)
        row_count = np.bincount(users, minlength=36043).astype(np.float32)
        instability = np.bincount(users, weights=std_full, minlength=36043).astype(np.float32)
        instability /= np.maximum(row_count, 1)
        if instability.max() > 0:
            instability /= instability.max()
        p_weight = np.clip(
            args.p_weight + .15 * instability[users]
            + .08 * (counts[users] >= 25) - .08 * (counts[users] <= 10),
            .25, .80,
        ).astype(np.float32)
        score = ((1 - p_weight) * q_full + p_weight * p_full).astype(np.float32)
        log(f"[Q/P-policy] adaptive base_P={args.p_weight:.2f}")
        del counts, row_count, instability, p_weight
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


def recvae_path(fold):
    return RECVAE / f"recvae_o{fold}.pt"


def freedom_path(fold):
    return FREEDOM_MM / f"freedom_image_o{fold}.pt"


def _chunked_image_graph(embedding: np.ndarray, k=10, chunk=768):
    """Build a normalized image kNN graph without a 19k x 19k dense matrix."""
    device = torch.device("cuda")
    image = torch.from_numpy(np.asarray(embedding, np.float32)).to(device)
    valid_image = image.norm(dim=1) > 1e-8
    image = torch.nn.functional.normalize(image, dim=1)
    rows, cols, edge_values = [], [], []
    with torch.inference_mode():
        for start in range(0, len(image), chunk):
            end = min(start + chunk, len(image))
            similarity = image[start:end] @ image.T
            similarity[:, ~valid_image] = -torch.inf
            local = torch.arange(end - start, device=device)
            similarity[local, torch.arange(start, end, device=device)] = -torch.inf
            values, index = torch.topk(similarity, k, dim=1)
            source = torch.arange(start, end, device=device).repeat_interleave(k)
            keep = valid_image[start:end].repeat_interleave(k) & torch.isfinite(values.reshape(-1))
            rows.append(source[keep]); cols.append(index.reshape(-1)[keep])
            edge_values.append(values.reshape(-1)[keep].clamp_min(0))
    row, col, values = torch.cat(rows), torch.cat(cols), torch.cat(edge_values)
    graph = torch.sparse_coo_tensor(torch.stack((row, col)), values, (len(image), len(image))).coalesce()
    degree = torch.sparse.sum(graph, 1).to_dense().clamp_min(1)
    idx = graph.indices(); value = graph.values() / degree[idx[0]].sqrt() / degree[idx[1]].sqrt()
    return torch.sparse_coo_tensor(idx, value, graph.shape).coalesce(), image


class MultimodalFreedomAssets(_BaseFreedomAssets):
    """Text + attributes + competition-provided product images."""

    def __init__(self, image_path: Path):
        super().__init__()
        self.image_path = Path(image_path)
        self._v4_ready = False

    def ensure(self):
        if self._v4_ready:
            return self.graphs, self.text
        if not self.image_path.exists():
            raise FileNotFoundError(
                f"Image embeddings are missing: {self.image_path}. "
                "Run zobbo0408_image_simclr.py first; it uses only provided image URLs."
            )
        graphs, text = super().ensure()
        image_graph, image = _chunked_image_graph(np.load(self.image_path), k=10)
        graphs["image"] = image_graph
        graphs["text+attr+image"] = ((graphs["text"] + graphs["attr"] + image_graph) / 3.0).coalesce()
        self.text = torch.nn.functional.normalize(torch.cat((text, image), dim=1), dim=1)
        self.graphs = graphs; self._v4_ready = True
        log(f"[freedom-image] embeddings={self.image_path} graph=text+attr+image")
        return self.graphs, self.text

    def close(self):
        super().close(); self._v4_ready = False


def _freedom_state(history, path, assets):
    if path.exists():
        return torch.load(path, weights_only=False)
    graphs, feature = assets.ensure()
    users, items = V2.E14.train_freedom(
        history, graphs, feature, cond="text+attr+image", seed=0
    )
    seen = history.groupby("user_id")["item_id"].apply(np.asarray)
    state = {
        "U": users.half().cpu(), "I": items.half().cpu(),
        "seen_u": np.repeat(seen.index.to_numpy(), seen.str.len()),
        "seen_i": np.concatenate(seen.to_numpy()),
        "modalities": "text+attr+image",
    }
    path.parent.mkdir(parents=True, exist_ok=True); torch.save(state, path)
    del users, items, seen; release()
    log(f"[freedom-image] saved={path}")
    return state


def fold_embedding(fold, full, assets):
    history, _ = split_per_user(full, seed=int(fold))
    return _freedom_state(history, freedom_path(fold), assets)


def full_embedding(full, assets):
    return _freedom_state(full, freedom_path("test"), assets)


def simplex_bundle(fold, history, args):
    global _CURRENT_FOLD
    _CURRENT_FOLD = fold
    return _v3_simplex_bundle(fold, history, args)


# Register contribution-pruned sources and V4 sources before constructing builder.
V4Builder = make_v4_builder(FT, V3.EnhancedBuilder, contribution_prune=True)


def recvae_config(args):
    return RecVAEConfig(
        hidden=args.recvae_hidden, latent=args.recvae_latent,
        dropout=args.recvae_dropout, epochs=args.recvae_epochs,
        batch_size=args.recvae_batch, lr=args.recvae_lr,
        beta=args.recvae_beta, gamma=args.recvae_gamma, seed=42,
    )


def build_context(history, metadata, freedom_state, sx_bundle, args):
    fold = "unknown" if _CURRENT_FOLD is None else _CURRENT_FOLD
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recvae = ensure_recvae(recvae_path(fold), history, recvae_config(args), device)
    ordering_v4 = StrongOrderingPack(history)
    builder = V4Builder(history, metadata).configure_v4(
        freedom_state, sx_bundle, recvae, ordering_v4
    )
    review = ReviewPreferencePack(history, metadata, args.review_features)
    legacy_ordering = OrderingPack(history)
    return builder, review, legacy_ordering


def build_base_frame(context, users, validation=None):
    builder, _, legacy_ordering = context
    frame = builder.build(users, batch=512)
    if validation is not None:
        frame = FT.label(frame, validation)
    frame = FT.add_rank_features(frame, R.RANKED)
    frame = legacy_ordering.add(frame)
    return V3.sanitize(frame)


def finish_frame(context, frame):
    return V3.sanitize(context[1].add(frame))


def build_frame(context, users, validation=None, unlabeled_only=False):
    frame = build_base_frame(context, users, validation)
    if unlabeled_only:
        frame = frame.loc[frame.y.to_numpy() == 0].reset_index(drop=True)
    frame = finish_frame(context, frame)
    log(f"[v4-frame] rows={len(frame):,} columns={frame.shape[1]}")
    return frame


def feature_list():
    frame = pd.read_pickle(sample_path(42, 0)).iloc[:5]
    features = R.feats_of(frame, "raw")
    extended = (
        "s_freedom", "s_simplex", "s_recvae", "s_order_v4",
        "r_freedom", "r_simplex", "r_recvae", "r_order_v4",
        "z_freedom", "z_simplex", "z_recvae", "z_order_v4",
        "pct_freedom", "pct_simplex", "pct_recvae", "pct_order_v4",
        "src_", "rev_", "pref_", "item_verified", "item_helpful", "v3_",
        "ord_", "r_ord_",
    )
    cat_features = [column for column in features if not column.startswith(extended)]
    log(f"[features-v4] extended={len(features)} catboost_base={len(cat_features)}")
    return features, cat_features


def _proxy_hardness(frame):
    rank_cols = [c for c in frame.columns if c.startswith("r_")]
    if rank_cols:
        return frame[rank_cols].min(axis=1).to_numpy(np.float32)
    return -frame.filter(regex="^s_").max(axis=1).to_numpy(np.float32)


def _listwise_rows(path, features, include_users, exclude_users, max_groups, negatives, seed):
    frame = pd.read_pickle(path)
    if include_users is not None:
        frame = frame[np.isin(frame.user_id.to_numpy(), include_users)]
    if exclude_users is not None:
        frame = frame[~np.isin(frame.user_id.to_numpy(), exclude_users)]
    positive_users = frame.loc[frame.y.to_numpy() == 1, "user_id"].unique()
    rng = np.random.default_rng(seed)
    if len(positive_users) > max_groups:
        positive_users = rng.choice(positive_users, max_groups, replace=False)
    frame = frame[np.isin(frame.user_id.to_numpy(), positive_users)].copy()
    frame["_hard"] = _proxy_hardness(frame)
    parts, groups = [], []
    for _, group in frame.groupby("user_id", sort=True):
        pos = group[group.y.to_numpy() == 1]
        neg = group[group.y.to_numpy() == 0].nsmallest(negatives, "_hard")
        if len(pos) and len(neg):
            chosen = pd.concat((pos, neg), ignore_index=True)
            parts.append(chosen); groups.append(len(chosen))
    if not parts:
        raise RuntimeError(f"No listwise groups from {path}")
    selected = pd.concat(parts, ignore_index=True)
    x = selected[features].to_numpy(np.float32)
    y = selected.y.to_numpy(np.float32)
    return x, y, groups


def train_listwise(name, paths, features, validation_users, args):
    model_path = MODELS / f"{name}_g{args.listwise_groups}_n{args.listwise_negatives}.txt"
    if model_path.exists():
        log(f"[listwise] loaded={model_path}")
        return lgb.Booster(model_file=str(model_path))
    xs, ys, groups = [], [], []
    for index, path in enumerate(paths):
        x, y, group = _listwise_rows(
            path, features, None, validation_users,
            args.listwise_groups, args.listwise_negatives,
            zlib.crc32(f"{name}-{index}".encode()),
        )
        xs.append(x); ys.append(y); groups.extend(group)
        log(f"[listwise-cache] fold={index + 1}/{len(paths)} rows={len(x):,} groups={len(group):,}")
    vx, vy, vgroup = _listwise_rows(
        paths[0], features, validation_users, None,
        args.listwise_val_groups, args.listwise_negatives, 2027,
    )
    train_set = lgb.Dataset(np.concatenate(xs), label=np.concatenate(ys), group=groups, free_raw_data=True)
    valid_set = lgb.Dataset(vx, label=vy, group=vgroup, reference=train_set, free_raw_data=True)
    params = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [20],
        "learning_rate": args.listwise_lr, "num_leaves": 63,
        "min_data_in_leaf": 80, "feature_fraction": .85, "bagging_fraction": .85,
        "bagging_freq": 1, "lambda_l1": .1, "lambda_l2": 1.0,
        "verbosity": -1, "seed": 42, "num_threads": args.listwise_threads,
    }
    model = lgb.train(
        params, train_set, num_boost_round=args.listwise_rounds,
        valid_sets=[valid_set], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(25)],
    )
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    importance = pd.Series(model.feature_importance("gain"), index=features).sort_values(ascending=False)
    log("[listwise-importance] " + ", ".join(f"{k}={v:.0f}" for k, v in importance.head(15).items()))
    del xs, ys, train_set, valid_set; release()
    return model


def train_xgb_v4(name, paths, features, validation_users, evaluation_users, max_bin):
    """V4-local XGBoost trainer with consistent QuantileDMatrix settings."""
    directory = MODELS / name
    directory.mkdir(parents=True, exist_ok=True)
    models, train_matrix, valid_matrix = [], None, None
    for seed in E15.SEEDS:
        model_path = directory / f"seed{seed}.json"
        tree_path = directory / f"seed{seed}.trees"
        model = xgb.Booster()
        if model_path.exists() and tree_path.exists():
            model.load_model(model_path)
            trees = int(tree_path.read_text())
        else:
            if train_matrix is None:
                started = time.time()
                train_matrix = xgb.QuantileDMatrix(
                    E15.SubIter(paths, features, validation_users, evaluation_users),
                    max_bin=max_bin,
                )
                valid = pd.read_pickle(paths[0])
                valid = valid[np.isin(valid.user_id.to_numpy(), validation_users)]
                valid_matrix = xgb.QuantileDMatrix(
                    valid[features].to_numpy(np.float32),
                    label=valid.y.to_numpy(np.float32),
                    ref=train_matrix,
                    max_bin=max_bin,
                )
                log(
                    f"[xgb-v4] train={train_matrix.num_row():,}x{len(features)} "
                    f"valid={len(valid):,} max_bin={max_bin} time={time.time()-started:.0f}s"
                )
                del valid; release()
            started = time.time()
            params = {**R.XGB_PARAMS, "seed": seed, "max_bin": max_bin}
            model = xgb.train(
                params, train_matrix, E15.MAX_ROUNDS,
                evals=[(valid_matrix, "val")],
                early_stopping_rounds=E15.ES, verbose_eval=False,
            )
            trees = model.best_iteration + 1
            model.save_model(model_path); tree_path.write_text(str(trees))
            log(
                f"[xgb-v4] seed={seed} trees={trees} "
                f"auc={model.best_score:.5f} time={time.time()-started:.0f}s"
            )
        models.append((model, trees))
    del train_matrix, valid_matrix; release()
    return models


def train_side(side, features, cat_features, args):
    users_a, users_b = V2.fixed_halves(); own = users_a if side == 0 else users_b
    other = users_b if side == 0 else users_a
    validation_users = np.random.default_rng(VAL_SEED).choice(np.sort(own), len(own) // 10, replace=False)
    paths = [sample_path(fold, side) for fold in FOLDS]
    suffix = "A" if side == 0 else "B"

    # The full V4 matrix (35.7M x 183) exceeds a 12GB RTX 3060 during GPU
    # histogram construction.  Preserve every positive and deterministically
    # retain half of the already 20%-sampled negatives: effective rate 10%.
    xgb_paths = V3.reduced_paths(
        paths, side, args.xgb_negative_keep, "xgb"
    )
    xgb_models = train_xgb_v4(
        f"v4_xgb_{suffix}", xgb_paths, features, validation_users, other,
        args.xgb_max_bin,
    )
    cat_models = V3.train_catboost(
        f"v4_cat_{suffix}", paths, cat_features, validation_users, MODELS,
        seeds=tuple(args.cat_seeds), keep_negative=args.cat_negative_keep,
    )
    # Default MLP keep-rate equals XGBoost keep-rate, so reuse the same reduced
    # files instead of storing another ~15GB duplicate cache.
    if abs(args.mlp_negative_keep - args.xgb_negative_keep) < 1e-9:
        mlp_paths = xgb_paths
    else:
        mlp_paths = V3.reduced_paths(
            paths, side, args.mlp_negative_keep, "mlp"
        )
    mlp_models = E15.train_mlp(
        f"v4_mlp_{suffix}", mlp_paths, features, validation_users
    )
    dcn_models = V3.train_dcn(
        f"v4_dcn_{suffix}", paths, features, validation_users, MODELS,
        seeds=tuple(args.seeds), epochs=args.dcn_epochs,
    )
    listwise = train_listwise(f"v4_list_{'AB'[side]}", paths, features, validation_users, args)
    return xgb_models, mlp_models, dcn_models, cat_models, listwise


def predict_components(frame, models, features, cat_features, negative_rate, cat_negative_keep, mlp_negative_keep):
    xgb_models, mlp_models, dcn_models, cat_models, listwise_model = models
    px = E15.calibrate(
        np.mean([R.predict(model, frame, features, trees) for model, trees in xgb_models], axis=0),
        negative_rate * _ACTIVE_ARGS.xgb_negative_keep,
    )
    prep, networks = mlp_models
    pm = E15.calibrate(
        NN.predict(networks, prep.transform(frame[features].to_numpy(np.float32))),
        negative_rate * mlp_negative_keep,
    )
    pdcn = E15.calibrate(V3.predict_dcn(dcn_models, frame, features), negative_rate)
    pcat = E15.calibrate(
        V3.predict_catboost(cat_models, frame, cat_features),
        negative_rate * cat_negative_keep,
    )
    raw = listwise_model.predict(
        frame[features].to_numpy(np.float32),
        num_iteration=listwise_model.best_iteration,
    )
    # LambdaRank scores are not probabilities; a per-user percentile gives a
    # stable scale for blending while preserving the learned ranking.
    listwise = pd.Series(raw).groupby(frame.user_id.to_numpy()).rank(pct=True).to_numpy(np.float32)
    return (
        px.astype(np.float32), pm.astype(np.float32),
        pdcn.astype(np.float32), pcat.astype(np.float32), listwise,
    )


def blend(frame, components, weights, dynamic=False):
    return (np.stack(components, axis=1) @ np.asarray(weights, np.float32)).astype(np.float32)


def _source_mask(names):
    return np.uint32(sum(FT.BIT[name] for name in names if name in FT.BIT))


def _candidate_ablation(records, eval_users):
    families = {
        "MultVAE": ["vae_50", "vae_100"],
        "RecVAE": ["recvae_50", "recvae_100"],
        "Ordering-v4": ["ordering_v4_100"],
    }
    denominator = 0.0
    stats = {name: {"hit": 0.0, "unique": 0.0, "without": 0.0} for name in families}
    full_hits = 0.0
    for frame, _, truth in records:
        y = frame.y.to_numpy(np.float32); src = frame.src.to_numpy(np.uint32)
        denominator += sum(min(len(truth.get(int(u), ())), 20) for u in eval_users)
        full_hits += y.sum()
        for name, sources in families.items():
            mask = _source_mask(sources)
            has = (src & mask) != 0
            remaining = (src & np.uint32(0xFFFFFFFF ^ int(mask))) != 0
            stats[name]["hit"] += y[has].sum()
            stats[name]["unique"] += y[has & ~remaining].sum()
            stats[name]["without"] += y[remaining].sum()
    log(f"[candidate-ablation] full Recall@20={full_hits/max(denominator,1):.5f}")
    for name, values in stats.items():
        log(
            f"[candidate-ablation] {name} hit={values['hit']/max(denominator,1):.5f} "
            f"unique={values['unique']/max(denominator,1):.5f} "
            f"without={values['without']/max(denominator,1):.5f}"
        )
    mult, rec = _source_mask(families["MultVAE"]), _source_mask(families["RecVAE"])
    both_hits = neither_hits = 0.0
    for frame, _, _ in records:
        y = frame.y.to_numpy(np.float32); src = frame.src.to_numpy(np.uint32)
        both_hits += y[((src & mult) != 0) & ((src & rec) != 0)].sum()
        neither_hits += y[(src & np.uint32(0xFFFFFFFF ^ int(mult | rec))) != 0].sum()
    log(f"[vae-comparison] overlap={both_hits/max(denominator,1):.5f} without-both={neither_hits/max(denominator,1):.5f}")


def local_search(models_a, features, cat_features, args):
    full = load_train(); _, users_b = V2.fixed_halves(); eval_users, _ = SL.split_b(users_b)
    metadata = FT.load_M(); assets = MultimodalFreedomAssets(args.image_embeddings); records = []
    for fold in EVAL_FOLDS:
        history, validation = split_per_user(full, seed=fold)
        freedom = fold_embedding(fold, full, assets); sx = simplex_bundle(fold, history, args)
        context = build_context(history, metadata, freedom, sx, args)
        truth_all = gt_from_df(validation); truth = {int(u): truth_all.get(int(u), set()) for u in eval_users}
        compact_parts, component_parts = [], [[], [], [], [], []]
        chunks = int(np.ceil(len(eval_users) / args.user_chunk))
        for chunk_id, chunk_users in V3.user_chunks(eval_users, args.user_chunk):
            frame = build_frame(context, chunk_users, validation)
            components = predict_components(
                frame, models_a, features, cat_features,
                args.negative_rate, args.cat_negative_keep, args.mlp_negative_keep,
            )
            compact_parts.append(frame[["user_id", "item_id", "src", "y"]].copy())
            for index, values in enumerate(components):
                component_parts[index].append(values)
            log(f"[local-chunk] fold={fold} chunk={chunk_id + 1}/{chunks} rows={len(frame):,}")
            del frame, components; release()
        compact = pd.concat(compact_parts, ignore_index=True)
        components = tuple(np.concatenate(parts) for parts in component_parts)
        records.append((compact, components, truth))
        del compact_parts, component_parts, context, sx, freedom, history, validation; release()
    assets.close(); _candidate_ablation(records, eval_users)

    best_score, best_base = -1.0, None

    def test(weights):
        hit_sum = den_sum = 0.0
        for frame, components, truth in records:
            score = blend(frame, components, weights)
            _, hits, den = V3.evaluate_score(frame, score, truth, eval_users)
            hit_sum += hits.sum(); den_sum += den.sum()
        return float(hit_sum / max(den_sum, 1))

    coarse = max(.10, args.blend_step * 2)
    for weights4 in V3.weight_grid(coarse):
        weights = np.r_[weights4, 0.0]
        score = test(weights)
        if score > best_score:
            best_score, best_base = score, weights4.copy()
    if args.blend_step < coarse:
        coarse_base = best_base.copy()
        for weights4 in V3.weight_grid(args.blend_step, coarse_base, coarse):
            weights = np.r_[weights4, 0.0]; score = test(weights)
            if score > best_score:
                best_score, best_base = score, weights4.copy()
    log(f"[blend-base4] Recall@20={best_score:.5f} weights={best_base.tolist()}")

    best_weights = np.r_[best_base, 0.0]
    for list_weight in np.arange(0.0, args.listwise_max_weight + 1e-9, args.listwise_weight_step):
        weights = np.r_[best_base * (1.0 - list_weight), list_weight]
        score = test(weights)
        log(
            f"[blend-listwise] xgb={weights[0]:.3f} mlp={weights[1]:.3f} "
            f"dcn={weights[2]:.3f} cat={weights[3]:.3f} list={weights[4]:.3f} Recall@20={score:.5f}"
        )
        if score > best_score:
            best_score, best_weights = score, weights.copy()
    policy = {
        "global_weights": best_weights.tolist(), "global_recall20": best_score,
        "use_dynamic": False, "rankers": ["XGBoost", "MLP", "DCN-V2", "CatBoost", "LambdaRank"],
        "qp": {"mode": "adaptive", "base_p_weight": .50, "clip": [.25, .80]},
    }
    POLICY_PATH.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    log(f"[validation] Interacted-Ranker-v4 Recall@20={best_score:.5f}")
    log(f"[best-weights] {best_weights.tolist()}")
    records.clear(); release()
    return best_score, policy


def load_policy():
    if POLICY_PATH.exists():
        return json.loads(POLICY_PATH.read_text())
    policy = {
        "global_weights": [.285, .5225, .095, .0475, .05],
        "global_recall20": None, "use_dynamic": False,
        "rankers": ["XGBoost", "MLP", "DCN-V2", "CatBoost", "LambdaRank"],
        "qp": {"mode": "adaptive", "base_p_weight": .50, "clip": [.25, .80]},
    }
    log("[blend-policy] V4 local cache missing; using conservative 5-ranker policy")
    return policy


def setup(args):
    V2.assert_environment()
    for path in (CACHE, SAMPLES, MODELS, SIMPLEX, RECVAE, FREEDOM_MM, PREDICTIONS):
        path.mkdir(parents=True, exist_ok=True)
    E15.MDIR = MODELS; E15.NEG_RATE = args.negative_rate
    R.KIND = "xgb"; R.XGB_PARAMS["device"] = "cuda" if V2.gpu.cuda_ok() else "cpu"
    R.XGB_PARAMS["max_bin"] = args.xgb_max_bin
    log("[policy-v4] candidate-prune=contribution ordering=exact-signed-top100-idf")
    log("[policy-v4] VAE=MultVAE+RecVAE FREEDOM=text+attr+image stacker=LambdaRank")
    log("[policy-v4] final Q/P=V3-adaptive base_P=0.50 clip=[0.25,0.80]")
    log(
        f"[memory-v4] XGBoost effective_negative_rate="
        f"{args.negative_rate * args.xgb_negative_keep:.3f} max_bin={args.xgb_max_bin}"
    )


def parse_args():
    p = argparse.ArgumentParser(description="Interacted Ranker v4")
    p.add_argument("--mode", choices=("prepare", "local", "final", "all", "merge"), default="all")
    p.add_argument("--p-folds", type=int, nargs="+", default=list(DEFAULT_P_FOLDS))
    p.add_argument("--negative-rate", type=float, default=.20)
    p.add_argument("--xgb-negative-keep", type=float, default=.50,
                   help="기존 오답 표본 중 XGBoost에 유지할 비율 (0.5 => 유효 오답률 10%%)")
    p.add_argument("--xgb-max-bin", type=int, default=128)
    p.add_argument("--qp-mode", choices=("fixed", "adaptive"), default="adaptive")
    p.add_argument("--p-weight", type=float, default=.50)
    p.add_argument("--blend-step", type=float, default=.05)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--cat-seeds", type=int, nargs="+", default=[42, 43])
    p.add_argument("--cat-negative-keep", type=float, default=.50)
    p.add_argument("--mlp-negative-keep", type=float, default=.50)
    p.add_argument("--dcn-epochs", type=int, default=6)
    p.add_argument("--simplex-dim", type=int, default=64)
    p.add_argument("--simplex-history", type=int, default=100)
    p.add_argument("--simplex-negatives", type=int, default=100)
    p.add_argument("--simplex-epochs", type=int, default=40)
    p.add_argument("--review-features", type=int, default=30000)
    p.add_argument("--user-chunk", type=int, default=750)
    p.add_argument("--recvae-hidden", type=int, default=600)
    p.add_argument("--recvae-latent", type=int, default=200)
    p.add_argument("--recvae-dropout", type=float, default=.5)
    p.add_argument("--recvae-epochs", type=int, default=20)
    p.add_argument("--recvae-batch", type=int, default=256)
    p.add_argument("--recvae-lr", type=float, default=5e-4)
    p.add_argument("--recvae-beta", type=float, default=.01)
    p.add_argument("--recvae-gamma", type=float, default=.005)
    p.add_argument("--image-embeddings", type=Path, default=OUTPUT_DIR / "zobbo0408_image_embeddings.npy")
    p.add_argument("--listwise-groups", type=int, default=1000)
    p.add_argument("--listwise-val-groups", type=int, default=2500)
    p.add_argument("--listwise-negatives", type=int, default=40)
    p.add_argument("--listwise-rounds", type=int, default=800)
    p.add_argument("--listwise-lr", type=float, default=.035)
    p.add_argument("--listwise-threads", type=int, default=6)
    p.add_argument("--listwise-max-weight", type=float, default=.40)
    p.add_argument("--listwise-weight-step", type=float, default=.05)
    p.add_argument("--submission-name", default="zobbo0408_interacted_ranker_v4")
    return p.parse_args()


def install_hooks(args):
    # V3's memory-safe orchestration is reused, but every stateful path is V4-only.
    V3.FOLDS = FOLDS; V3.EVAL_FOLDS = EVAL_FOLDS; V3.DEFAULT_P_FOLDS = DEFAULT_P_FOLDS
    V3.CACHE = CACHE; V3.SAMPLES = SAMPLES; V3.MODELS = MODELS
    V3.SIMPLEX = SIMPLEX; V3.PREDICTIONS = PREDICTIONS
    V3.REFERENCE = REFERENCE; V3.POLICY_PATH = POLICY_PATH; V3.META_PATH = META_PATH
    V3.sample_path = sample_path; V3.simplex_path = simplex_path; V3.prediction_path = prediction_path
    V3.EnhancedBuilder = V4Builder
    V3.simplex_bundle = simplex_bundle; V3.build_context = build_context
    V3.build_base_frame = build_base_frame; V3.finish_frame = finish_frame; V3.build_frame = build_frame
    V3.feature_list = feature_list; V3.train_side = train_side
    V3.predict_components = predict_components; V3.blend = blend
    V3.local_search = local_search; V3.load_policy = load_policy; V3.setup = setup
    V2.FreedomAssets = lambda: MultimodalFreedomAssets(args.image_embeddings)
    V2.fold_embedding = fold_embedding; V2.full_embedding = full_embedding


def main():
    global _ACTIVE_ARGS
    args = parse_args(); _ACTIVE_ARGS = args; install_hooks(args); setup(args)
    validation = submission = None
    if args.mode == "merge":
        submission = memory_safe_cached_submission(args)
        META_PATH.write_text(json.dumps({
            "pipeline": "Interacted Ranker v4",
            "validation_recall20": None, "submission": str(submission),
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "merge": "memory-safe cached Q/P merge after final-stage OOM",
        }, indent=2), encoding="utf-8")
        return
    V3.prepare_samples(args)
    if args.mode == "prepare":
        return
    features, cat_features = feature_list()
    models_a = train_side(0, features, cat_features, args)
    if args.mode in ("local", "all"):
        validation, policy = local_search(models_a, features, cat_features, args)
    else:
        policy = load_policy()
    if args.mode == "local":
        return
    models_b = train_side(1, features, cat_features, args)
    submission = V3.final_submission(models_a, models_b, features, cat_features, policy, args)
    META_PATH.write_text(json.dumps({
        "pipeline": "Interacted Ranker v4", "features": len(features),
        "validation_recall20": validation, "submission": str(submission),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "blend_policy": policy,
        "components": [
            "contribution-pruned V8 sources", "Mult-VAE", "RecVAE",
            "exact signed Ordering ±1/2/3/5/10/30/100 Top-100 IDF",
            "FREEDOM text+attributes+images", "SimpleX", "review preference pack",
            "XGBoost", "MLP", "DCN-V2", "CatBoost", "LambdaRank listwise",
            "V3 adaptive Q/P blend",
        ],
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
