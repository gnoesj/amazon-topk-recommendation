"""Export exact V3 Top-100 predictions for rank-aware team ensembling.

This script does not retrain V3 when its checkpoints exist.  It rebuilds the
missing Q/P test prediction caches with the exact configuration recorded in
V3 run_metadata.json, applies the original fixed Q:P=0.95:0.05 policy, removes
seen items, and exports both a portable CSV.GZ and a compact NPZ file.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import zobbo0408_interacted_ranker_v3 as V3  # noqa: E402
from src.config import N_ITEMS, SUBMISSION_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402


DEFAULT_CACHE = ROOT / "outputs" / "zobbo0408_interacted_ranker_v3"


def log(message):
    print(message, flush=True)


def release(*values):
    for value in values:
        del value
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def load_exact_args(cache: Path, user_chunk: int):
    metadata_path = cache / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing V3 metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    arguments = dict(metadata["arguments"])
    arguments["mode"] = "final"
    arguments["user_chunk"] = int(user_chunk)
    arguments["submission_name"] = "zobbo0408_v3_top100_export"
    required = {
        "p_folds", "negative_rate", "qp_mode", "p_weight", "seeds",
        "cat_seeds", "cat_negative_keep", "mlp_negative_keep", "dcn_epochs",
        "simplex_dim", "simplex_history", "simplex_negatives",
        "simplex_epochs", "review_features", "user_chunk",
    }
    missing = required.difference(arguments)
    if missing:
        raise KeyError("V3 metadata is missing arguments: " + ", ".join(sorted(missing)))
    policy = metadata.get("blend_policy")
    if not policy or "global_weights" not in policy:
        raise KeyError("V3 metadata does not contain the original blend policy")
    return SimpleNamespace(**arguments), metadata, policy


def ensure_prediction_caches(args, policy):
    """Build only missing test predictions; completed Q/P files are reused."""
    full = load_train()
    features, cat_features = V3.feature_list()
    log(f"[v3-top100] loading cached rankers features={len(features)}")
    models_a = V3.train_side(0, features, cat_features, args)
    models_b = V3.train_side(1, features, cat_features, args)
    metadata = V3.FT.load_M()
    assets = V3.V2.FreedomAssets()
    q = V3.build_q(full, models_a, models_b, features, cat_features, policy, args, assets)
    del q
    gc.collect()
    for number, fold in enumerate(args.p_folds, 1):
        prediction = V3.build_p_fold(
            int(fold), full, models_a, models_b, features, cat_features,
            policy, args, metadata, assets,
        )
        del prediction
        gc.collect()
        log(f"[v3-top100] P cache {number}/{len(args.p_folds)} fold={fold} ready")
    assets.close()
    return full


def preflight(args):
    required = [V3.REFERENCE]
    required += [V3.sample_path(fold, side) for fold in V3.FOLDS for side in (0, 1)]
    required += [V3.simplex_path("test")]
    required += [V3.simplex_path(int(fold)) for fold in args.p_folds]
    missing = [str(path) for path in required if not Path(path).exists()]
    model_files = list(V3.MODELS.rglob("*")) if V3.MODELS.exists() else []
    model_files = [path for path in model_files if path.is_file()]
    free_gib = shutil.disk_usage(ROOT).free / 2**30
    if missing:
        preview = "\n  ".join(missing[:10])
        raise FileNotFoundError(f"V3 Top-100 preflight missing {len(missing)} caches:\n  {preview}")
    if len(model_files) < 10:
        raise FileNotFoundError(f"V3 Top-100 preflight found only {len(model_files)} model files")
    if free_gib < 12:
        raise OSError(f"V3 Top-100 preflight requires at least 12GiB free; found {free_gib:.1f}GiB")
    log(
        f"[v3-top100-preflight] ok samples={len(V3.FOLDS) * 2} "
        f"simplex={len(args.p_folds) + 1} models={len(model_files)} free={free_gib:.1f}GiB"
    )


def load_final_scores(args, p_weight: float):
    q_path = V3.prediction_path("Q", "test")
    if not q_path.exists():
        raise FileNotFoundError(f"Missing Q prediction: {q_path}")
    q = pd.read_pickle(q_path)["pred"].astype(np.float32).rename("q_score")
    p_sum = None
    for number, fold in enumerate(args.p_folds, 1):
        path = V3.prediction_path("P", int(fold))
        if not path.exists():
            raise FileNotFoundError(f"Missing P prediction: {path}")
        part = pd.read_pickle(path)["pred"].astype(np.float32)
        p_sum = part if p_sum is None else p_sum.add(part, fill_value=0).astype(np.float32)
        log(f"[v3-top100] aggregate P {number}/{len(args.p_folds)} rows={len(p_sum):,}")
        del part
        gc.collect()
    p = (p_sum / np.float32(len(args.p_folds))).astype(np.float32).rename("p_score")
    merged = q.to_frame().join(p, how="outer")
    merged.fillna(0, inplace=True)
    merged["final_score"] = (
        (1.0 - p_weight) * merged.q_score.to_numpy(np.float32)
        + p_weight * merged.p_score.to_numpy(np.float32)
    ).astype(np.float32)
    del q, p, p_sum
    gc.collect()
    return merged


def select_top100(merged, full, k: int):
    keys = merged.index.to_numpy(np.int64)
    users = (keys // 100_000).astype(np.int32)
    items = (keys % 100_000).astype(np.int32)
    scores = merged.final_score.to_numpy(np.float32)
    q_scores = merged.q_score.to_numpy(np.float32)
    p_scores = merged.p_score.to_numpy(np.float32)
    order = np.lexsort((-scores, users))
    test_users = np.sort(np.asarray(load_test_users(), np.int32))
    seen = user_item_sets(full)
    popularity = np.bincount(full.item_id.to_numpy(np.int32), minlength=N_ITEMS)
    popular = np.argsort(-popularity, kind="stable").astype(np.int32)

    total = len(test_users) * k
    out_user = np.repeat(test_users, k)
    out_item = np.empty(total, np.int32)
    out_rank = np.tile(np.arange(1, k + 1, dtype=np.uint16), len(test_users))
    out_score = np.empty(total, np.float32)
    out_q = np.empty(total, np.float32)
    out_p = np.empty(total, np.float32)

    sorted_users = users[order]
    starts = np.searchsorted(sorted_users, test_users, side="left")
    ends = np.searchsorted(sorted_users, test_users, side="right")
    fallback_count = 0
    for position, user in enumerate(test_users):
        destination = position * k
        chosen = set()
        count = 0
        for row in order[starts[position]:ends[position]]:
            item = int(items[row])
            if item in chosen or item in seen.get(int(user), set()):
                continue
            target = destination + count
            out_item[target] = item
            out_score[target] = scores[row]
            out_q[target] = q_scores[row]
            out_p[target] = p_scores[row]
            chosen.add(item); count += 1
            if count == k:
                break
        if count < k:
            minimum = float(out_score[destination:destination + count].min()) if count else 0.0
            for item in popular:
                item = int(item)
                if item in chosen or item in seen.get(int(user), set()):
                    continue
                target = destination + count
                out_item[target] = item
                out_score[target] = minimum - np.float32((count + 1) * 1e-6)
                out_q[target] = 0.0; out_p[target] = 0.0
                chosen.add(item); count += 1; fallback_count += 1
                if count == k:
                    break
        if count != k:
            raise RuntimeError(f"user {user}: only {count}/{k} recommendations")
        if (position + 1) % 4000 == 0 or position + 1 == len(test_users):
            log(f"[v3-top100] selected users={position + 1:,}/{len(test_users):,}")
    return out_user, out_item, out_rank, out_score, out_q, out_p, fallback_count


def validate_export(user, item, rank, full, k):
    expected_users = np.sort(np.asarray(load_test_users(), np.int32))
    if len(user) != len(expected_users) * k:
        raise AssertionError("Top-100 export row count mismatch")
    if not np.array_equal(user[::k], expected_users):
        raise AssertionError("Top-100 export user order mismatch")
    if not np.all(rank.reshape(-1, k) == np.arange(1, k + 1)):
        raise AssertionError("Top-100 ranks are not exactly 1..K")
    seen = user_item_sets(full)
    for offset, u in enumerate(expected_users):
        values = item[offset * k:(offset + 1) * k]
        if len(np.unique(values)) != k:
            raise AssertionError(f"user {u}: duplicate items")
        if set(map(int, values)).intersection(seen.get(int(u), set())):
            raise AssertionError(f"user {u}: seen item included")
    log(f"[v3-top100] validation=ok users={len(expected_users):,} rows={len(user):,} k={k}")


def save_outputs(arrays, name):
    user, item, rank, score, q_score, p_score = arrays
    SUBMISSION_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M")
    stem = SUBMISSION_DIR / f"{stamp}_{name}"
    csv_path = stem.with_suffix(".csv.gz")
    npz_path = stem.with_suffix(".npz")
    frame = pd.DataFrame({
        "user_id": user, "item_id": item, "rank": rank,
        "final_score": score, "q_score": q_score, "p_score": p_score,
    })
    frame.to_csv(csv_path, index=False, compression={"method": "gzip", "compresslevel": 3})
    np.savez_compressed(
        npz_path, user_id=user, item_id=item, rank=rank,
        final_score=score, q_score=q_score, p_score=p_score,
    )
    log(f"[v3-top100] CSV.GZ={csv_path} size={csv_path.stat().st_size / 2**20:.1f}MiB")
    log(f"[v3-top100] NPZ={npz_path} size={npz_path.stat().st_size / 2**20:.1f}MiB")
    return csv_path, npz_path


def parse_args():
    parser = argparse.ArgumentParser(description="Export exact V3 per-user Top-100 ranks and scores")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--user-chunk", type=int, default=250)
    parser.add_argument("--name", default="zobbo0408_v3_top100")
    parser.add_argument("--cache-only", action="store_true", help="Build missing Q/P caches but do not export")
    parser.add_argument("--preflight-only", action="store_true", help="Check all reusable V3 assets without inference")
    return parser.parse_args()


def main():
    cli = parse_args()
    if cli.k < 20 or cli.k > N_ITEMS:
        raise ValueError("--k must be between 20 and the number of items")
    args, metadata, policy = load_exact_args(DEFAULT_CACHE, cli.user_chunk)
    V3.setup(args)
    preflight(args)
    if cli.preflight_only:
        return
    if args.qp_mode != "fixed":
        raise RuntimeError("Recorded V3 was not the expected fixed Q/P policy")
    p_weight = float(args.p_weight)
    log(
        f"[v3-top100] exact_config p_folds={list(args.p_folds)} "
        f"Q={1-p_weight:.2f} P={p_weight:.2f} weights={policy['global_weights']}"
    )
    full = ensure_prediction_caches(args, policy)
    if cli.cache_only:
        log("[v3-top100] cache-only completed")
        return
    merged = load_final_scores(args, p_weight)
    selected = select_top100(merged, full, cli.k)
    del merged
    gc.collect()
    validate_export(*selected[:3], full, cli.k)
    save_outputs(selected[:6], cli.name)
    log(f"[v3-top100] fallback_popularity_rows={selected[6]:,}")


if __name__ == "__main__":
    main()
