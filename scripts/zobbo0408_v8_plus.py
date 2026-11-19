"""V8+ adaptive stacker built on the team's validated V8 pipeline.

This script does not reproduce expensive V8 feature/model training.  It uses
the saved out-of-fold V8 predictions, which already contain the important V8
advantages:

* 16 interaction folds and about 28.6M sampled training rows;
* 98/101 candidate, rank, source, temporal, attribute, and activity features;
* XGBoost, CatBoost, and MLP base rankers;
* negative sampling with probability calibration;
* Q distribution mapping and P test-time subsample averaging.

V8 used one global hand-written blend.  V8+ learns a small nonlinear stacker
from the three calibrated predictions and their within-user ranks.  Users are
split before stacker fitting, so the local V8+ score is measured on users not
used to fit the stacker.  The base V8 code and artifacts remain attributed to
kwonyeonghun; this adaptive stacking layer is the zobbo0408 extension.

The separate ``zobbo0408_clean_fullranker.py`` applies our ablation policy:
Review is removed and LightGCN is candidate-only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import xgboost as xgb
except ImportError as error:
    raise SystemExit("xgboost is required: python -m pip install xgboost") from error

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402


V8_DIR = Path(__file__).resolve().parent / "V8_MultiFold16_RankerBlend"
V8_LOCAL = OUTPUT_DIR / "V8_local"
MODEL_PREFIX = "zobbo0408_v8_plus_stacker"
BASE_COLUMNS = ("xgb", "cat", "mlp")


def run_step(command: list[str], label: str):
    """Run one prerequisite as a separate process and stop on any failure."""
    print(f"[prepare-v8] start={label}", flush=True)
    completed = subprocess.run(
        [sys.executable, "-u", *command],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    print(f"[prepare-v8] end={label} exit={completed.returncode}", flush=True)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def prepare_v8(local_only: bool):
    """Build the complete V8 dependency chain, skipping cached artifacts.

    Local mode creates all 16 interaction folds and the three heterogeneous
    rankers needed for ``pred8.npz``.  Final mode additionally creates the
    full-history test features, unused P folds 16..23, Q mapping, and the V8
    Q/P blend.  Every official V8 component is executed in its own process so
    GPU/CPU memory is released before the next stage starts.
    """
    scripts = Path(__file__).resolve().parent
    v3 = scripts / "V3_MultVAE_QmapSubsampleMix"
    v5 = scripts / "V5_SubsampleEnsemble16"
    v6 = scripts / "V6_XGB_CatBoost_RankerBlend"
    v7 = scripts / "V7_XGB_CatBoost_MLP_RankerBlend"
    v8 = scripts / "V8_MultiFold16_RankerBlend"

    # V8 training folds 42,1,2 use V3; folds 3..15 use V5.  Their feature
    # builders contain the validated 17 sources and 98/101 ranker features.
    for seed in (42, 1, 2):
        run_step(
            [str(v3 / "features.py"), "--outer", str(seed)],
            f"V3 feature fold {seed}",
        )
    for seed in range(3, 16):
        run_step(
            [str(v5 / "features.py"), "--outer", str(seed)],
            f"V5 feature fold {seed}",
        )

    run_step(
        [str(v6 / "analysis" / "v6_local.py"), "--kinds", "xgb", "cat"],
        "V6 XGBoost+CatBoost local",
    )
    run_step(
        [str(v7 / "analysis" / "v7_local.py")],
        "V7 MLP local",
    )
    run_step(
        [str(v8 / "analysis" / "v8_local.py")],
        "V8 16-fold local",
    )
    if local_only:
        return

    # Final Q uses full-history test features.  P uses interaction folds that
    # were not used in the 16-fold ranker training.
    run_step([str(v3 / "features.py"), "--test"], "V3 full-history test features")
    for seed in range(16, 24):
        run_step(
            [str(v8 / "features.py"), "--outer", str(seed)],
            f"V8 unused P fold {seed}",
        )
    p_seeds = [str(seed) for seed in range(16, 24)]
    run_step(
        [
            str(v8 / "ranker.py"),
            "final",
            "--feats",
            "raw",
            "--p-weights",
            "0.5",
            "--cat-weights",
            "0.3",
            "--mlp-weights",
            "0.2",
            "--xgb-seeds",
            "42",
            "43",
            "44",
            "--cat-seeds",
            "42",
            "43",
            "--mlp-seeds",
            "42",
            "43",
            "44",
            "45",
            "46",
            "--p-subsamples",
            *p_seeds,
        ],
        "V8 final Q/P pipeline",
    )


def calibrated_probability(values: np.ndarray, negative_rate: float) -> np.ndarray:
    """Undo the odds change caused by retaining only a fraction of negatives."""
    values = np.clip(np.asarray(values, np.float64), 1e-7, 1 - 1e-7)
    return (
        negative_rate * values
        / (negative_rate * values + 1.0 - values)
    ).astype(np.float32)


def fixed_blend(frame: pd.DataFrame, cat_weight=0.30, mlp_weight=0.20):
    tree = (1.0 - cat_weight) * frame["xgb"].to_numpy() + cat_weight * frame[
        "cat"
    ].to_numpy()
    return ((1.0 - mlp_weight) * tree + mlp_weight * frame["mlp"].to_numpy()).astype(
        np.float32
    )


def _rank_features(frame: pd.DataFrame) -> list[np.ndarray]:
    """Return normalized ranks and max-normalized scores within each user."""
    grouped = frame.groupby("user_id", sort=False)
    size = grouped["item_id"].transform("size").to_numpy(np.float32)
    result = []
    for column in BASE_COLUMNS:
        rank = grouped[column].rank(ascending=False, method="average").to_numpy(
            np.float32
        )
        maximum = grouped[column].transform("max").to_numpy(np.float32)
        result.extend(
            [
                rank / np.maximum(size, 1.0),
                frame[column].to_numpy(np.float32) / (np.abs(maximum) + 1e-7),
            ]
        )
    return result


def stack_features(frame: pd.DataFrame) -> np.ndarray:
    """Small, scale-robust feature set for combining the three V8 rankers."""
    scores = frame.loc[:, list(BASE_COLUMNS)].to_numpy(np.float32)
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    mean = scores.mean(axis=1)
    std = scores.std(axis=1)
    spread = scores.max(axis=1) - scores.min(axis=1)
    products = np.column_stack(
        (
            scores[:, 0] * scores[:, 1],
            scores[:, 0] * scores[:, 2],
            scores[:, 1] * scores[:, 2],
        )
    )
    fixed = fixed_blend(frame)
    result = np.column_stack(
        (
            scores,
            logits,
            mean,
            std,
            spread,
            products,
            fixed,
            *_rank_features(frame),
        )
    ).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise FloatingPointError("V8+ stack features contain non-finite values")
    return result


def local_frame() -> tuple[pd.DataFrame, dict[int, set[int]]]:
    """Load V8 local predictions and attach labels from the common split."""
    prediction_path = V8_LOCAL / "pred8.npz"
    ui_path = OUTPUT_DIR / "V6_local" / "ob_ui.npy"
    if not prediction_path.exists() or not ui_path.exists():
        raise FileNotFoundError(
            "V8 local caches are missing. Run the documented V6/V7/V8 local "
            "pipeline before V8+."
        )
    user_ids, item_ids = np.load(ui_path)
    values = dict(np.load(prediction_path))
    frame = pd.DataFrame(
        {
            "user_id": user_ids.astype(np.int32),
            "item_id": item_ids.astype(np.int32),
            **{name: values[name].astype(np.float32) for name in BASE_COLUMNS},
        }
    )
    _, validation = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(validation)
    frame["y"] = np.fromiter(
        (
            int(int(item) in gt.get(int(user), set()))
            for user, item in zip(frame["user_id"], frame["item_id"])
        ),
        dtype=np.int8,
        count=len(frame),
    )
    return frame, gt


def user_recall(frame: pd.DataFrame, values: np.ndarray, gt, users) -> float:
    """Compute competition Recall@20 on a specified user subset."""
    subset = frame["user_id"].isin(users).to_numpy()
    work = frame.loc[subset, ["user_id", "item_id"]].copy()
    work["score"] = values[subset]
    work.sort_values(["user_id", "score"], ascending=[True, False], inplace=True)
    top = work.groupby("user_id", sort=False).head(K)
    recommendations = top.groupby("user_id", sort=False)["item_id"].apply(list)
    hits = denominator = 0
    for user in users:
        truth = gt[int(user)]
        hits += len(set(recommendations.get(int(user), [])) & truth)
        denominator += min(len(truth), K)
    return hits / max(denominator, 1)


def sampled_rows(frame, train_users, negative_rate, seed):
    user_mask = frame["user_id"].isin(train_users).to_numpy()
    labels = frame["y"].to_numpy()
    rng = np.random.default_rng(seed)
    keep = user_mask & ((labels == 1) | (rng.random(len(frame)) < negative_rate))
    return np.flatnonzero(keep)


def train_stackers(frame, train_users, args, model_prefix=MODEL_PREFIX):
    features = stack_features(frame)
    rows = sampled_rows(frame, train_users, args.negative_rate, args.seed)
    matrix = xgb.QuantileDMatrix(
        features[rows], label=frame["y"].to_numpy()[rows], max_bin=args.max_bin
    )
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "eta": args.learning_rate,
        "tree_method": "hist",
        "device": args.device,
        "max_depth": args.max_depth,
        "min_child_weight": 10,
        "subsample": 0.85,
        "colsample_bytree": 0.9,
        "lambda": 20.0,
        "max_bin": args.max_bin,
    }
    models = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        model = xgb.train({**params, "seed": seed}, matrix, args.rounds)
        path = OUTPUT_DIR / f"{model_prefix}_s{seed}.json"
        model.save_model(path)
        models.append(model)
        print(f"[stacker] seed={seed} rows={len(rows):,} model={path}")
    return models, features


def predict_models(models, features, negative_rate):
    matrix = xgb.DMatrix(features)
    raw = np.mean([model.predict(matrix) for model in models], axis=0)
    return calibrated_probability(raw, negative_rate)


def tune_fixed_blend(frame, gt, train_users):
    best = (-1.0, 0.30, 0.20)
    for cat_weight in (0.0, 0.15, 0.30, 0.45):
        for mlp_weight in (0.0, 0.10, 0.20, 0.30, 0.40):
            values = fixed_blend(frame, cat_weight, mlp_weight)
            score = user_recall(frame, values, gt, train_users)
            if score > best[0]:
                best = (score, cat_weight, mlp_weight)
    print(
        f"[fixed-tune] train_recall={best[0]:.5f} "
        f"cat_weight={best[1]:.2f} mlp_weight={best[2]:.2f}"
    )
    return best


def local(args):
    if args.prepare_v8:
        prepare_v8(local_only=True)
    frame, gt = local_frame()
    users = np.array(sorted(set(frame["user_id"])), dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    cut = len(users) // 2
    train_users, eval_users = users[:cut], users[cut:]
    fixed_train, cat_weight, mlp_weight = tune_fixed_blend(frame, gt, train_users)
    tuned_values = fixed_blend(frame, cat_weight, mlp_weight)
    fixed_eval = user_recall(frame, tuned_values, gt, eval_users)
    # Evaluation checkpoints use only the stack-train users.
    models, features = train_stackers(
        frame, train_users, args, model_prefix=f"{MODEL_PREFIX}_eval"
    )
    stack_values = predict_models(models, features, args.negative_rate)
    stack_eval = user_recall(frame, stack_values, gt, eval_users)
    original_eval = user_recall(frame, fixed_blend(frame), gt, eval_users)
    print(f"[validation] V8-fixed-original Recall@20={original_eval:.5f}")
    print(f"[validation] V8-fixed-tuned Recall@20={fixed_eval:.5f}")
    print(f"[validation] V8+-stacker Recall@20={stack_eval:.5f}")
    # Refit on every local B user only after the unbiased score has been
    # measured.  These are the checkpoints consumed by ``--mode final``.
    final_models, _ = train_stackers(
        frame, users, args, model_prefix=MODEL_PREFIX
    )
    del final_models
    print(f"[refit] users={len(users):,} purpose=final-submission")
    metadata = {
        "negative_rate": args.negative_rate,
        "seeds": args.seeds,
        "cat_weight": cat_weight,
        "mlp_weight": mlp_weight,
        "fixed_train": fixed_train,
        "original_eval": original_eval,
        "fixed_eval": fixed_eval,
        "stack_eval": stack_eval,
        "train_users": len(train_users),
        "eval_users": len(eval_users),
        "provenance": "V8 base by kwonyeonghun; adaptive stacker by zobbo0408",
    }
    path = OUTPUT_DIR / f"{MODEL_PREFIX}_metadata.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[metadata] {path}")


def load_stackers(args):
    models = []
    for seed in args.seeds:
        path = OUTPUT_DIR / f"{MODEL_PREFIX}_s{seed}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing V8+ model: {path}. Run --mode local first.")
        model = xgb.Booster()
        model.load_model(path)
        models.append(model)
    return models


def frame_from_cache(path: Path) -> pd.DataFrame:
    frame = pd.read_pickle(path).copy()
    key = frame.index.to_numpy(np.int64)
    frame["user_id"] = (key // 100_000).astype(np.int32)
    frame["item_id"] = (key % 100_000).astype(np.int32)
    missing = set(BASE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing V8 prediction columns: {sorted(missing)}")
    return frame


def score_cached_frame(frame, models, args):
    return predict_models(models, stack_features(frame), args.negative_rate)


def final(args):
    """Apply the learned stacker to V8 Q/P caches and create a submission."""
    if args.prepare_v8:
        prepare_v8(local_only=False)
    models = load_stackers(args)
    q_path = OUTPUT_DIR / f"kwonyeonghun_V8_Q_{args.v8_features}.pkl"
    p_paths = [
        OUTPUT_DIR / f"kwonyeonghun_V8_P{seed}_{args.v8_features}.pkl"
        for seed in args.p_seeds
    ]
    if not q_path.exists() or any(not path.exists() for path in p_paths):
        missing = [str(path) for path in [q_path, *p_paths] if not path.exists()]
        raise FileNotFoundError(
            "V8 Q/P prediction caches are required for final mode. Missing: "
            + ", ".join(missing)
        )
    q = frame_from_cache(q_path)
    q_score = pd.Series(score_cached_frame(q, models, args), index=q.index)
    p_parts = []
    for path in p_paths:
        frame = frame_from_cache(path)
        p_parts.append(pd.Series(score_cached_frame(frame, models, args), index=frame.index))
        print(f"[P] scored={path.name} rows={len(frame):,}")
    # Missing candidates in a P subsample receive zero, matching V8.
    p_score = pd.concat(p_parts).groupby(level=0).sum() / len(p_parts)
    union = q_score.index.union(p_score.index)
    score = (
        args.q_weight * q_score.reindex(union, fill_value=0.0)
        + (1.0 - args.q_weight) * p_score.reindex(union, fill_value=0.0)
    )
    keys = score.index.to_numpy(np.int64)
    table = pd.DataFrame(
        {
            "user_id": (keys // 100_000).astype(np.int32),
            "item_id": (keys % 100_000).astype(np.int32),
            "score": score.to_numpy(np.float32),
        }
    )
    seen = user_item_sets(load_train())
    table = table[
        [
            item not in seen.get(int(user), set())
            for user, item in zip(table.user_id, table.item_id)
        ]
    ]
    table.sort_values(["user_id", "score"], ascending=[True, False], inplace=True)
    recommendations = {
        int(user): values.head(K).tolist()
        for user, values in table.groupby("user_id", sort=False)["item_id"]
    }
    test_users = load_test_users()
    if set(map(int, test_users)) != set(recommendations):
        raise RuntimeError("V8+ candidate union does not cover every test user")
    if any(len(items) < K for items in recommendations.values()):
        raise RuntimeError("V8+ candidate union produced fewer than 20 unseen items")
    path = save_submission(
        recommendations,
        test_users,
        name=args.submission_name,
        seen=seen,
    )
    print(f"[submission] {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "final"), default="local")
    parser.add_argument(
        "--prepare-v8",
        action="store_true",
        help="build every official V8 prerequisite in isolated processes",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--negative-rate", type=float, default=0.10)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--v8-features", default="raw")
    parser.add_argument("--p-seeds", type=int, nargs="+", default=list(range(16, 24)))
    parser.add_argument("--q-weight", type=float, default=0.50)
    parser.add_argument("--submission-name", default="zobbo0408_v8_plus")
    return parser.parse_args()


def main():
    args = parse_args()
    print("[provenance] V8 base pipeline and predictions: kwonyeonghun")
    print("[provenance] adaptive stacking extension: zobbo0408")
    print("[ablation-policy] removed=review candidate_only=lightgcn")
    if args.mode == "local":
        local(args)
    else:
        final(args)


if __name__ == "__main__":
    main()
