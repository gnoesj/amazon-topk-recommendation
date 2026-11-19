"""Memory-safe V8 feature builder with LightGCN candidate expansion.

Unlike the first Integrated Ranker experiment, LightGCN candidates are added
inside V8's candidate builder.  Every added item therefore receives the real
RP3b, EASE, BPR, LSA, transition, ordering, metadata and activity features;
no V8 column is filled with a synthetic zero.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
V3 = Path(__file__).resolve().parent / "V3_MultVAE_QmapSubsampleMix"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3 / "gnoesj_base"))
sys.path.insert(0, str(V3))

from src.config import OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402
from zobbo0408_lightgcn import (  # noqa: E402
    TrainConfig,
    fit as fit_lightgcn,
    make_score_fn,
)

import features as V8F  # noqa: E402


SOURCE_NAME = "lightgcn_100"
SOURCE_COLUMN = "s_lightgcn"


def register_source():
    if SOURCE_NAME not in V8F.BIT:
        V8F.SOURCES.append((SOURCE_NAME, SOURCE_COLUMN, 100, False))
        V8F.BIT[SOURCE_NAME] = 1 << (len(V8F.SOURCES) - 1)


class IntegratedFeatureBuilder(V8F.FeatureBuilderV3):
    def __init__(self, history, metadata, lightgcn_scores):
        self.lightgcn_scores = lightgcn_scores
        super().__init__(history, metadata)

    def _scores(self, users, profile):
        scores = super()._scores(users, profile)
        scores[SOURCE_COLUMN] = self.lightgcn_scores(users)
        return scores


def fit_candidate_model(history, epochs, device):
    config = TrainConfig(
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
        history, validation=None, config=config, fixed_epochs=epochs
    )
    model.eval()
    with torch.no_grad():
        user_vectors, item_vectors = model.propagate(graph)
    return make_score_fn(user_vectors, item_vectors)


def fixed_user_halves():
    users = np.sort(load_test_users()).astype(np.int32)
    users_a = np.random.default_rng(0).choice(
        users, len(users) // 2, replace=False
    ).astype(np.int32)
    users_b = np.setdiff1d(users, users_a).astype(np.int32)
    return np.sort(users_a), users_b


def output_path(mode, outer, part):
    stem = "test" if mode == "test" else f"o{outer}"
    return OUTPUT_DIR / f"zobbo0408_integrated_v8_{stem}_{part}.pkl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fold", "test"), required=True)
    parser.add_argument("--outer", type=int, default=42)
    parser.add_argument("--lightgcn-epochs", type=int, default=240)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    register_source()

    full = load_train()
    if args.mode == "test":
        history, validation = full, None
    else:
        history, validation = split_per_user(full, seed=args.outer)
    score_fn = fit_candidate_model(history, args.lightgcn_epochs, args.device)
    builder = IntegratedFeatureBuilder(history, V8F.load_M(), score_fn)
    users_a, users_b = fixed_user_halves()

    for part, users in (("A", users_a), ("B", users_b)):
        target = output_path(args.mode, args.outer, part)
        if target.exists():
            print(f"[integrated-v8-cache] existing={target}")
            continue
        started = time.time()
        frame = builder.build(users)
        if validation is not None:
            frame = V8F.label(frame, validation)
        # Explicit source indicator remains available after generic src drops.
        frame["from_lightgcn"] = (
            (frame["src"].to_numpy(np.uint32) & V8F.BIT[SOURCE_NAME]) != 0
        ).astype(np.int8)
        pd.to_pickle(frame, target)
        print(
            f"[integrated-v8-cache] saved={target} rows={len(frame):,} "
            f"columns={len(frame.columns)} time={time.time() - started:.1f}s"
        )
        del frame
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
