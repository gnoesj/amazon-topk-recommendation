"""Integrated Ranker v2: 16-fold FREEDOM + XGBoost/MLP + Q/P blending.

This is the zobbo0408, memory-safe integration of the team-best pipeline from
``origin/sean237333`` commit ``af7edf5``.  The statistical model is kept
faithful to the validated V9 configuration:

* 16 interaction folds, all positives + 20% sampled negatives;
* V8's 98 features plus FREEDOM score/global-rank/candidate-rank features;
* 0.60 XGBoost(FREEDOM) + 0.40 MLP(base features);
* negative-sampling probability calibration;
* 0.50 full-history quantile-mapped Q + 0.50 eight-fold cross-fit P.

Unlike the original experiment scripts, this runner does not require the
large full-fold pickle files to remain on disk.  It builds one fold and one
user half at a time, saves only sampled training rows, and discards the wide
candidate frame before moving on.

Expected RTX 3060 runtime from an empty cache: roughly 4-6 hours.  Re-running
with completed caches is substantially faster.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]  # 저장소 루트 (src/)
BASE = Path(__file__).resolve().parent  # 이 폴더 (V9 기반 후보·특징·랭커)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "공통모듈"))  # 두 시스템 공통 모듈
sys.path.insert(0, str(BASE))

import features as FT  # noqa: E402
import gpu_ops as gpu  # noqa: E402
import ranker as R  # noqa: E402
import ranker_blend as NN  # noqa: E402
import freedom_feature as E14  # noqa: E402
import fold16_training as E15  # noqa: E402
import freedom_model as FR  # noqa: E402
import local_eval as SL  # noqa: E402
from base_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402


FOLDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
EVAL_FOLDS = (42, 1, 2)
DEFAULT_P_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
NEG_RATE = 0.20
VAL_SEED = 2027
XGB_WEIGHT = 0.60
MLP_WEIGHT = 0.40

CACHE_DIR = OUTPUT_DIR / "zobbo0408_integrated_ranker_v2"
SAMPLE_DIR = CACHE_DIR / "samples"
MODEL_DIR = CACHE_DIR / "models"
FREEDOM_DIR = CACHE_DIR / "freedom"
PRED_DIR = CACHE_DIR / "predictions"
REFERENCE_PATH = CACHE_DIR / "qmap_reference.pkl"
META_PATH = CACHE_DIR / "run_metadata.json"

# Redirect the reused team modules into our own cache namespace.
E14.EDIR = FREEDOM_DIR
E15.MDIR = MODEL_DIR
E15.NEG_RATE = NEG_RATE


def elapsed(start: float) -> str:
    seconds = int(time.time() - start)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def fixed_halves() -> tuple[np.ndarray, np.ndarray]:
    users = np.sort(load_test_users()).astype(np.int32)
    users_a = np.sort(
        np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    ).astype(np.int32)
    users_b = np.setdiff1d(users, users_a).astype(np.int32)
    return users_a, users_b


def sample_path(fold: int, side: int) -> Path:
    return SAMPLE_DIR / f"fold{fold}_{'AB'[side]}_sub20.pkl"


def freedom_path(fold: int | str) -> Path:
    return FREEDOM_DIR / f"freedom_o{fold}.pt"


def prediction_path(kind: str, fold: int | str) -> Path:
    return PRED_DIR / f"{kind}_{fold}.pkl"


def release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def assert_environment() -> None:
    required = [
        OUTPUT_DIR / "gnoesj_meta_arrays.pkl",
        OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required V8 metadata caches are missing:\n  " + "\n  ".join(missing)
        )
    if not torch.cuda.is_available():
        raise RuntimeError("FREEDOM preparation requires the CUDA GPU in this runner.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FREEDOM_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"


class FreedomAssets:
    """Build the dense text/attribute similarities only when a cache is absent."""

    def __init__(self) -> None:
        self.graphs = None
        self.text = None

    def ensure(self):
        if self.graphs is None:
            metadata = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
            text = np.load(
                OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy"
            ).astype(np.float32)
            self.graphs, self.text = FR.item_graphs(metadata, text)
            del metadata, text
        return self.graphs, self.text

    def close(self) -> None:
        self.graphs = None
        self.text = None
        release_cuda()


def fold_embedding(
    fold: int, full: pd.DataFrame, assets: FreedomAssets
) -> dict:
    if freedom_path(fold).exists():
        return E14.fold_embed(fold, full, None, None)
    graphs, text = assets.ensure()
    return E14.fold_embed(fold, full, graphs, text)


def full_embedding(full: pd.DataFrame, assets: FreedomAssets) -> dict:
    path = freedom_path("test")
    if path.exists():
        return torch.load(path, weights_only=False)
    graphs, text = assets.ensure()
    started = time.time()
    users, items = E14.train_freedom(full, graphs, text)
    seen = full.groupby("user_id")["item_id"].apply(np.asarray)
    state = {
        "U": users.half().cpu(),
        "I": items.half().cpu(),
        "seen_u": np.repeat(seen.index.to_numpy(), seen.str.len()),
        "seen_i": np.concatenate(seen.to_numpy()),
    }
    torch.save(state, path)
    log(f"[freedom-test] saved={path} time={elapsed(started)}")
    del users, items, seen
    release_cuda()
    return state


def add_all_features(
    builder: FT.FeatureBuilderV3,
    users: np.ndarray,
    validation: pd.DataFrame | None,
    embedding: dict,
) -> pd.DataFrame:
    frame = builder.build(users)
    if validation is not None:
        frame = FT.label(frame, validation)
    frame = FT.add_rank_features(frame, R.RANKED)
    return E14.add_feats(frame, embedding)


def deterministic_sample(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    frame = R.with_pos(frame).reset_index(drop=True)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    keep = (frame["y"].to_numpy() == 1) | (rng.random(len(frame)) < NEG_RATE)
    return frame.loc[keep].reset_index(drop=True)


def prepare_training_samples() -> None:
    """Create only the 32 sampled fold halves; never save full wide folds."""
    assert_environment()
    started = time.time()
    full = load_train()
    users_a, users_b = fixed_halves()
    metadata = FT.load_M()
    assets = FreedomAssets()

    for fold in FOLDS:
        targets = [sample_path(fold, side) for side in (0, 1)]
        if all(path.exists() for path in targets) and (
            fold != 42 or REFERENCE_PATH.exists()
        ):
            log(f"[prepare] fold={fold} cached")
            continue
        fold_start = time.time()
        history, validation = split_per_user(full, seed=fold)
        embedding = fold_embedding(fold, full, assets)
        builder = FT.FeatureBuilderV3(history, metadata)

        for side, users in enumerate((users_a, users_b)):
            target = targets[side]
            need_reference = fold == 42 and side == 1 and not REFERENCE_PATH.exists()
            if target.exists() and not need_reference:
                continue
            frame = add_all_features(builder, users, validation, embedding)
            if need_reference:
                reference = frame.sample(
                    min(1_500_000, len(frame)), random_state=0
                ).reset_index(drop=True)
                pd.to_pickle(reference, REFERENCE_PATH)
                log(f"[prepare] qmap-reference rows={len(reference):,}")
                del reference
            before = len(frame)
            sampled = deterministic_sample(frame, target.stem)
            pd.to_pickle(sampled, target)
            log(
                f"[prepare] fold={fold} side={'AB'[side]} "
                f"rows={before:,}->{len(sampled):,} positives={int(sampled.y.sum()):,}"
            )
            del frame, sampled
            release_cuda()

        del builder, history, validation, embedding
        release_cuda()
        log(f"[prepare] fold={fold} time={elapsed(fold_start)} total={elapsed(started)}")

    assets.close()
    log(f"[prepare] complete total={elapsed(started)}")


def feature_lists() -> tuple[list[str], list[str]]:
    first = pd.read_pickle(sample_path(42, 0)).iloc[:5]
    base = R.feats_of(first.drop(columns=E14.NEW), "raw")
    return base, base + list(E14.NEW)


def train_side(
    side: int, features_base: list[str], features_freedom: list[str]
):
    users_a, users_b = fixed_halves()
    own, other = (users_a, users_b) if side == 0 else (users_b, users_a)
    validation_users = np.random.default_rng(VAL_SEED).choice(
        np.sort(own), len(own) // 10, replace=False
    )
    paths = [sample_path(fold, side) for fold in FOLDS]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError("Training samples are incomplete; run --mode prepare first.")
    suffix = "A" if side == 0 else "B"
    xgb_models = E15.train_xgb(
        f"xgbF16_{suffix}", paths, features_freedom, validation_users, other
    )
    mlp_models = E15.train_mlp(
        f"mlp16_{suffix}", paths, features_base, validation_users
    )
    return xgb_models, mlp_models


def predict_blend(
    frame: pd.DataFrame,
    xgb_models,
    mlp_models,
    features_base: list[str],
    features_freedom: list[str],
) -> np.ndarray:
    px = E15.calibrate(
        np.mean(
            [
                R.predict(model, frame, features_freedom, trees)
                for model, trees in xgb_models
            ],
            axis=0,
        )
    )
    prep, models = mlp_models
    transformed = prep.transform(frame[features_base].to_numpy(np.float32))
    pm = E15.calibrate(NN.predict(models, transformed))
    del transformed
    return (XGB_WEIGHT * px + MLP_WEIGHT * pm).astype(np.float32)


def local_validation(models_a, features_base, features_freedom) -> float:
    """Fixed-weight B1 evaluation over folds 42, 1 and 2."""
    started = time.time()
    full = load_train()
    _, users_b = fixed_halves()
    eval_users, _ = SL.split_b(users_b)
    metadata = FT.load_M()
    assets = FreedomAssets()
    total_hits = 0.0
    total_den = 0.0

    for fold in EVAL_FOLDS:
        history, validation = split_per_user(full, seed=fold)
        builder = FT.FeatureBuilderV3(history, metadata)
        embedding = fold_embedding(fold, full, assets)
        frame = add_all_features(builder, eval_users, validation, embedding)
        truth_all = gt_from_df(validation)
        truth = {int(user): truth_all.get(int(user), set()) for user in eval_users}
        score = predict_blend(
            frame, models_a[0], models_a[1], features_base, features_freedom
        )
        hit = SL.hits(
            frame.user_id.to_numpy(), frame.item_id.to_numpy(), score, truth, eval_users
        )
        den = np.array([min(len(truth[int(user)]), K) for user in eval_users])
        total_hits += float(hit.sum())
        total_den += float(den.sum())
        fold_score = float(hit.sum() / den.sum())
        log(f"[validation] fold={fold} Recall@20={fold_score:.5f}")
        del history, validation, builder, embedding, frame, score, hit, den
        release_cuda()

    assets.close()
    result = total_hits / total_den
    log(f"[validation] Integrated-Ranker-v2 Recall@20={result:.5f} time={elapsed(started)}")
    return result


def narrow_prediction(frame: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"pred": score.astype(np.float32)}, index=R._key(frame)
    )


def build_q(
    full: pd.DataFrame,
    models_a,
    models_b,
    features_base,
    features_freedom,
    assets: FreedomAssets,
) -> pd.DataFrame:
    path = prediction_path("Q", "test")
    if path.exists():
        return pd.read_pickle(path)
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError("Q-map reference is missing; run --mode prepare first.")
    reference = pd.read_pickle(REFERENCE_PATH)
    map_columns = [
        column
        for column in features_freedom
        if column in reference.columns and not column.startswith(("r_", "z_"))
    ]
    metadata = FT.load_M()
    embedding = full_embedding(full, assets)
    builder = FT.FeatureBuilderV3(full, metadata)
    users_a, users_b = fixed_halves()
    parts = []

    for side, users in enumerate((users_a, users_b)):
        frame = add_all_features(builder, users, None, embedding)
        R.qmap(frame, reference, map_columns)
        pa = predict_blend(
            frame, models_a[0], models_a[1], features_base, features_freedom
        )
        pb = predict_blend(
            frame, models_b[0], models_b[1], features_base, features_freedom
        )
        parts.append(narrow_prediction(frame, 0.5 * pa + 0.5 * pb))
        log(f"[Q] side={'AB'[side]} rows={len(frame):,}")
        del frame, pa, pb
        release_cuda()

    result = pd.concat(parts)
    pd.to_pickle(result, path)
    del parts, builder, embedding, reference
    release_cuda()
    return result


def build_p_fold(
    fold: int,
    full: pd.DataFrame,
    models_a,
    models_b,
    features_base,
    features_freedom,
    metadata,
    assets: FreedomAssets,
) -> pd.DataFrame:
    path = prediction_path("P", fold)
    if path.exists():
        return pd.read_pickle(path)
    history, validation = split_per_user(full, seed=fold)
    embedding = fold_embedding(fold, full, assets)
    builder = FT.FeatureBuilderV3(history, metadata)
    users_a, users_b = fixed_halves()
    parts = []

    # Cross-fit: rows for A users are predicted by B-user models and vice versa.
    for side, users in enumerate((users_a, users_b)):
        frame = builder.build(users)
        frame = FT.label(frame, validation)
        frame = FT.add_rank_features(frame, R.RANKED)
        frame = frame.loc[frame.y.to_numpy() == 0].reset_index(drop=True)
        frame = E14.add_feats(frame, embedding)
        models = models_b if side == 0 else models_a
        score = predict_blend(
            frame, models[0], models[1], features_base, features_freedom
        )
        parts.append(narrow_prediction(frame, score))
        log(f"[P] fold={fold} side={'AB'[side]} rows={len(frame):,}")
        del frame, score
        release_cuda()

    result = pd.concat(parts)
    pd.to_pickle(result, path)
    del parts, builder, embedding, history, validation
    release_cuda()
    return result


def average_p(paths: list[Path]) -> pd.DataFrame:
    total = None
    for index, path in enumerate(paths, start=1):
        part = pd.read_pickle(path)
        if total is None:
            total = part.rename(columns={"pred": "sum"})
        else:
            merged = pd.concat(
                [total, part.rename(columns={"pred": "sum"})]
            )
            total = merged.groupby(level=0, sort=False)["sum"].sum().to_frame()
            del merged
        del part
        gc.collect()
        log(f"[P-average] folds={index}/{len(paths)} rows={len(total):,}")
    total["pred"] = (total.pop("sum") / len(paths)).astype(np.float32)
    return total


def final_submission(
    models_a,
    models_b,
    features_base,
    features_freedom,
    p_folds: tuple[int, ...],
    p_weight: float,
    submission_name: str,
) -> Path:
    started = time.time()
    full = load_train()
    metadata = FT.load_M()
    assets = FreedomAssets()
    q = build_q(
        full,
        models_a,
        models_b,
        features_base,
        features_freedom,
        assets,
    )
    paths = []
    for fold in p_folds:
        part = build_p_fold(
            fold,
            full,
            models_a,
            models_b,
            features_base,
            features_freedom,
            metadata,
            assets,
        )
        paths.append(prediction_path("P", fold))
        del part
        release_cuda()
    assets.close()

    p = average_p(paths)
    merged = q.join(p, how="outer", lsuffix="_q", rsuffix="_p")
    qv = merged.pred_q.fillna(0).to_numpy(np.float32)
    pv = merged.pred_p.fillna(0).to_numpy(np.float32)
    score = ((1.0 - p_weight) * qv + p_weight * pv).astype(np.float32)
    keys = merged.index.to_numpy(np.int64)
    users, items = keys // 100000, keys % 100000
    recommendations = R.top_k(users, items, score)
    path = save_submission(
        recommendations,
        load_test_users(),
        submission_name,
        seen=user_item_sets(full),
    )
    log(f"[submission] ready={path} time={elapsed(started)}")
    return path


def write_metadata(args, validation: float | None, submission: Path | None) -> None:
    data = {
        "pipeline": "Integrated Ranker v2",
        "source_reference": "origin/sean237333@af7edf5",
        "folds": list(FOLDS),
        "negative_rate": NEG_RATE,
        "xgb_weight": XGB_WEIGHT,
        "mlp_weight": MLP_WEIGHT,
        "p_folds": list(args.p_folds),
        "p_weight": args.p_weight,
        "validation_recall20": validation,
        "submission": str(submission) if submission else None,
    }
    META_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Integrated Ranker v2")
    parser.add_argument(
        "--mode", choices=("prepare", "local", "final", "all"), default="all"
    )
    parser.add_argument(
        "--p-folds", type=int, nargs="+", default=list(DEFAULT_P_FOLDS)
    )
    parser.add_argument("--p-weight", type=float, default=0.50)
    parser.add_argument(
        "--submission-name", default="zobbo0408_integrated_ranker_v2"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assert_environment()
    validation = None
    submission = None

    if args.mode in ("prepare", "local", "final", "all"):
        prepare_training_samples()
    if args.mode == "prepare":
        write_metadata(args, None, None)
        return

    features_base, features_freedom = feature_lists()
    log(
        f"[features] base={len(features_base)} freedom={len(features_freedom)} "
        f"(added={E14.NEW})"
    )
    models_a = train_side(0, features_base, features_freedom)

    if args.mode in ("local", "all"):
        validation = local_validation(
            models_a, features_base, features_freedom
        )
    if args.mode == "local":
        write_metadata(args, validation, None)
        return

    models_b = train_side(1, features_base, features_freedom)
    submission = final_submission(
        models_a,
        models_b,
        features_base,
        features_freedom,
        tuple(args.p_folds),
        args.p_weight,
        args.submission_name,
    )
    write_metadata(args, validation, submission)


if __name__ == "__main__":
    main()
