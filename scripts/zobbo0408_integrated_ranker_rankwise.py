"""Three-fold Integrated Ranker with complete V8 features and LambdaRank."""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
V8 = Path(__file__).resolve().parent / "V8_MultiFold16_RankerBlend"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V8 / "gnoesj_base"))
sys.path.insert(0, str(V8))

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

import ranker as R  # noqa: E402


MODEL_DIR = OUTPUT_DIR / "zobbo0408_integrated_rankwise_models"
FOLDS = (42, 1, 2)


def feature_path(mode, seed, part):
    stem = "test" if mode == "test" else f"o{seed}"
    return OUTPUT_DIR / f"zobbo0408_integrated_v8_{stem}_{part}.pkl"


def run_feature_builder(mode, seed, args):
    targets = [feature_path(mode, seed, part) for part in ("A", "B")]
    if all(path.exists() for path in targets):
        return
    command = [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "zobbo0408_integrated_v8_features.py"),
        "--mode",
        mode,
        "--lightgcn-epochs",
        str(args.lightgcn_epochs),
        "--device",
        args.device,
    ]
    if mode == "fold":
        command += ["--outer", str(seed)]
    print(f"[prepare-features] {' '.join(command)}")
    subprocess.run(command, cwd=ROOT, check=True)


def load_ranked(path):
    frame = R.load(path)
    numeric = frame.select_dtypes(include=[np.number]).columns
    for column in numeric:
        values = frame[column].to_numpy(copy=False)
        if np.issubdtype(values.dtype, np.floating):
            np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return frame


def sample_queries(frame, rate, seed):
    positive_user = frame.groupby("user_id", sort=False).y.transform("max").to_numpy() > 0
    frame = frame.loc[positive_user].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keep = (frame.y.to_numpy() == 1) | (rng.random(len(frame)) < rate)
    frame = frame.loc[keep].sort_values(["user_id", "item_id"]).reset_index(drop=True)
    return frame


def features_of(frame):
    columns = R.feats_of(frame.iloc[:5], "raw")
    # Candidate-only LightGCN: retain only its explicit source flag.
    return [column for column in columns if column != "s_lightgcn"]


def dmatrix(frame, features, reference=None):
    return xgb.QuantileDMatrix(
        frame[features],
        label=frame.y.to_numpy(np.float32),
        qid=frame.user_id.to_numpy(np.int32),
        ref=reference,
        max_bin=256,
    )


def parameters(seed, device):
    return {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@20",
        "eta": 0.03,
        "tree_method": "hist",
        "device": device,
        "grow_policy": "lossguide",
        "max_depth": 0,
        "max_leaves": 63,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.85,
        "lambda": 10.0,
        "max_bin": 256,
        "lambdarank_pair_method": "topk",
        "lambdarank_num_pair_per_sample": 20,
        "seed": seed,
    }


def predict(model, frame, features, rounds, chunk=1_000_000):
    result = np.empty(len(frame), dtype=np.float32)
    for start in range(0, len(frame), chunk):
        end = min(start + chunk, len(frame))
        matrix = xgb.DMatrix(frame.iloc[start:end][features])
        result[start:end] = model.predict(
            matrix, iteration_range=(0, rounds)
        ).astype(np.float32)
    return result


def recommendations(frame, scores, k=K):
    work = frame[["user_id", "item_id"]].copy()
    work["score"] = scores
    work.sort_values(["user_id", "score"], ascending=[True, False], inplace=True)
    return work.groupby("user_id", sort=False).head(k).groupby("user_id").item_id.apply(list).to_dict()


def local_recall(frame, scores, truth):
    users = set(frame.user_id.astype(int).unique())
    local_truth = {user: value for user, value in truth.items() if user in users}
    return recall_at_k(recommendations(frame, scores), local_truth)


def qmap_in_place(frame, reference, features, knots=257):
    """Map full-history test features to the 90%-history train distribution."""
    quantiles = np.linspace(0, 1, knots)
    for index, column in enumerate(features, start=1):
        if column.startswith(("r_", "z_", "from_")):
            continue
        source = reference[column].to_numpy(np.float32)
        target = frame[column].to_numpy(np.float32)
        source = source[np.isfinite(source)]
        target_finite = target[np.isfinite(target)]
        if len(source) == 0 or len(target_finite) == 0:
            continue
        source_knots = np.quantile(source, quantiles)
        target_knots = np.quantile(target_finite, quantiles)
        unique, positions = np.unique(target_knots, return_index=True)
        if len(unique) > 1:
            frame[column] = np.interp(
                target, unique, source_knots[positions]
            ).astype(np.float32)
        if index % 10 == 0:
            print(f"[qmap] columns={index}/{len(features)}")
    return frame


def train_local(train, valid, features, args):
    dtrain = dmatrix(train, features)
    dvalid = dmatrix(valid, features, reference=dtrain)
    models, rounds = [], []
    for seed in args.seeds:
        model = xgb.train(
            parameters(seed, args.xgb_device),
            dtrain,
            num_boost_round=args.rounds,
            evals=[(dvalid, "validation")],
            early_stopping_rounds=args.early_stopping,
            verbose_eval=50,
        )
        used = model.best_iteration + 1
        models.append(model)
        rounds.append(used)
        print(f"[lambdarank-local] seed={seed} rounds={used}")
    return models, rounds


def train_final(train, features, rounds, args):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    matrix = dmatrix(train, features)
    models = []
    final_rounds = max(1, int(np.median(rounds)))
    for seed in args.seeds:
        model = xgb.train(
            parameters(seed, args.xgb_device),
            matrix,
            num_boost_round=final_rounds,
            verbose_eval=False,
        )
        model.save_model(MODEL_DIR / f"ranker_seed{seed}.json")
        models.append(model)
        print(f"[lambdarank-final] seed={seed} rounds={final_rounds}")
    return models, final_rounds


def parse_args():
    parser = argparse.ArgumentParser(description="Integrated Ranker Rankwise")
    parser.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--negative-rate", type=float, default=0.20)
    parser.add_argument("--lightgcn-epochs", type=int, default=240)
    parser.add_argument("--rounds", type=int, default=2500)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--xgb-device", default="cuda")
    parser.add_argument("--submission-name", default="zobbo0408_integrated_rankwise")
    parser.add_argument("--local-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    full_history = load_train()
    _, validation = split_per_user(full_history, seed=SEED)
    truth = gt_from_df(validation)

    for fold in args.folds:
        run_feature_builder("fold", fold, args)

    train_parts = []
    for fold in args.folds:
        frame = load_ranked(feature_path("fold", fold, "A"))
        train_parts.append(
            sample_queries(frame, args.negative_rate, SEED + fold)
        )
        del frame
        gc.collect()
    train = pd.concat(train_parts, ignore_index=True)
    train.sort_values(["user_id", "item_id"], inplace=True)
    valid_full = load_ranked(feature_path("fold", 42, "B"))
    valid = sample_queries(valid_full, args.negative_rate, SEED + 1000)
    features = features_of(train)
    print(
        f"[rankwise-data] train={len(train):,} valid={len(valid):,} "
        f"features={len(features)} folds={args.folds}"
    )
    local_models, local_rounds = train_local(train, valid, features, args)
    local_scores = np.mean(
        [predict(model, valid_full, features, rounds) for model, rounds in zip(local_models, local_rounds)],
        axis=0,
    )
    score = local_recall(valid_full, local_scores, truth)
    print(f"[validation] Integrated-Rankwise Recall@20={score:.5f}")
    metadata = {
        "validation": float(score),
        "folds": args.folds,
        "seeds": args.seeds,
        "features": features,
        "rounds": local_rounds,
        "selection_policy": "forced_integrated",
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.local_only:
        return

    del valid, valid_full, local_scores, local_models
    final_parts = [train]
    for fold in args.folds:
        frame = load_ranked(feature_path("fold", fold, "B"))
        final_parts.append(
            sample_queries(frame, args.negative_rate, SEED + 2000 + fold)
        )
        del frame
        gc.collect()
    final_train = pd.concat(final_parts, ignore_index=True)
    final_train.sort_values(["user_id", "item_id"], inplace=True)
    reference = final_train[features].sample(
        min(500_000, len(final_train)), random_state=SEED
    ).copy()
    models, final_rounds = train_final(
        final_train, features, local_rounds, args
    )
    del final_train, final_parts, train
    gc.collect()

    run_feature_builder("test", 0, args)
    prediction_parts = []
    for part in ("A", "B"):
        frame = load_ranked(feature_path("test", 0, part))
        qmap_in_place(frame, reference, features)
        individual = []
        for seed, model in zip(args.seeds, models):
            values = predict(model, frame, features, final_rounds)
            np.save(MODEL_DIR / f"test_{part}_seed{seed}.npy", values)
            individual.append(values)
        scores = np.mean(individual, axis=0).astype(np.float32)
        prediction_parts.append(
            pd.DataFrame(
                {
                    "user_id": frame.user_id.to_numpy(np.int32),
                    "item_id": frame.item_id.to_numpy(np.int32),
                    "score": scores,
                }
            )
        )
        del frame, individual, scores
        gc.collect()

    predictions = pd.concat(prediction_parts, ignore_index=True)
    recs = recommendations(predictions, predictions.score.to_numpy(np.float32))
    test_users = load_test_users()
    seen = user_item_sets(full_history)
    popularity = full_history.item_id.value_counts().index.to_numpy(np.int32)
    for user in test_users:
        user = int(user)
        chosen = recs.get(user, [])
        for item in popularity:
            item = int(item)
            if item not in seen.get(user, set()) and item not in chosen:
                chosen.append(item)
            if len(chosen) == K:
                break
        recs[user] = chosen[:K]
    path = save_submission(
        recs, test_users, args.submission_name, seen=seen
    )
    print(f"[submission] ready={path}")


if __name__ == "__main__":
    main()
