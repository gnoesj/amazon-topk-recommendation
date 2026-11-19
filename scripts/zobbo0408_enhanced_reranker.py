"""Enhanced reranker: strong four-model candidates + four auxiliary signals.

Candidate generators:
  Ordering Hybrid, LightGCN, item-metadata TF-IDF, ALS.
Auxiliary reranking-only features:
  fixed SASRec, Review-TFIDF, Metadata Two-Tower, UserKNN.

Weak auxiliary models never add candidates, so they cannot remove the strong
base models' candidate quality. They only help reorder the existing union.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_reviews, load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from zobbo0408_content_tfidf import build_item_features  # noqa: E402
from zobbo0408_ease import make_score_fn as ease_score_fn  # noqa: E402
from zobbo0408_ensemble import minmax_rows  # noqa: E402
from zobbo0408_feature5_ensemble import best_checkpoint  # noqa: E402
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402
from zobbo0408_metadata_tower import (  # noqa: E402
    Config as MetadataConfig,
    MetadataTower,
    build_metadata,
    make_score as metadata_score,
)
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_review_tfidf import build_model as build_review_model  # noqa: E402
from zobbo0408_sasrec import (  # noqa: E402
    Config as SASConfig,
    SASRec,
    build_sequences,
    score_fn as sasrec_score,
)
from zobbo0408_score_reranker import (  # noqa: E402
    BASE_WEIGHTS,
    build_base_models,
    mask_seen,
    user_context,
)
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402
from zobbo0408_userknn import (  # noqa: E402
    find_neighbors as userknn_find_neighbors,
    neighbor_matrix as userknn_neighbor_matrix,
    popularity_prior as userknn_popularity_prior,
    score_fn as userknn_score_fn,
)


class EnhancedReranker(nn.Module):
    """Nonlinear interaction network for 9 model scores + user context."""

    # 9 raw scores + 10 base/base products + 20 base/aux products + 5 user = 44
    INPUT_DIM = 44

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(self.INPUT_DIM, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(48, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(-1)


def build_auxiliary_models(train_part, profile, args, device):
    sas_checkpoint = best_checkpoint(
        "*_zobbo0408_sasrec_validation.pt",
        lambda x: x.get("config", {}).get("split") == args.split
        and x.get("config", {}).get("padding_fix", False),
    )
    sas_config = SASConfig(
        **{
            key: value
            for key, value in sas_checkpoint["config"].items()
            if key in SASConfig.__dataclass_fields__
        }
    )
    sas_model = SASRec(sas_config).to(device)
    sas_model.load_state_dict(sas_checkpoint["state_dict"])
    sas_model.eval()
    sequences = build_sequences(train_part)
    raw_sas = sasrec_score(
        sas_model, sequences, device, sas_config.max_len
    )

    reviews = load_reviews(
        ["title", "text", "helpful_vote", "verified_purchase"]
    )
    _, raw_review = build_review_model(
        train_part, reviews, args.review_features, "word", 2
    )

    metadata_checkpoint = best_checkpoint(
        "*_zobbo0408_metadata_tower_validation.pt"
    )
    metadata_config = MetadataConfig(
        **{
            key: value
            for key, value in metadata_checkpoint["config"].items()
            if key in MetadataConfig.__dataclass_fields__
        }
    )
    categorical, numeric, sizes = build_metadata()
    metadata_model = MetadataTower(
        metadata_config, sizes, categorical, numeric
    ).to(device)
    metadata_model.load_state_dict(metadata_checkpoint["state_dict"])
    metadata_model.eval()
    raw_metadata = metadata_score(metadata_model, device)

    user_indices, user_similarity = userknn_find_neighbors(
        profile,
        args.userknn_neighbors,
        args.userknn_iuf_power,
        args.userknn_jobs,
    )
    user_weights = userknn_neighbor_matrix(
        user_indices, user_similarity, args.userknn_neighbors
    )
    raw_userknn = userknn_score_fn(
        profile,
        user_weights,
        userknn_popularity_prior(train_part),
        0.0,
    )

    def auxiliary(users):
        return [
            minmax_rows(raw_sas(users).astype(np.float32)),
            minmax_rows(raw_review(users).astype(np.float32)),
            minmax_rows(raw_metadata(users).astype(np.float32)),
            minmax_rows(raw_userknn(users).astype(np.float32)),
        ]

    return auxiliary


def find_best_ease_checkpoint(explicit_path=None):
    if explicit_path is not None:
        paths = [explicit_path]
    else:
        paths = list(OUTPUT_DIR.glob("*_zobbo0408_ease_validation.npz"))
    candidates = []
    for path in paths:
        with np.load(path, allow_pickle=False) as checkpoint:
            validation = float(checkpoint["validation"])
        candidates.append((validation, path))
    if not candidates:
        raise FileNotFoundError("Low-Rank EASE validation checkpoint not found")
    validation, path = max(candidates, key=lambda value: value[0])
    print(f"[ease] checkpoint={path} validation={validation:.5f}")
    return path


def add_ease_to_base(train_part, raw_base_fn, args):
    path = find_best_ease_checkpoint(args.ease_checkpoint)
    with np.load(path, allow_pickle=False) as checkpoint:
        factors = checkpoint["factors"].astype(np.float32, copy=True)
        diagonal = checkpoint["diagonal_precision"].astype(
            np.float32, copy=True
        )
    interaction = to_csr(train_part)
    raw_ease = ease_score_fn(interaction, factors, diagonal)

    def base_with_ease(users):
        scores = raw_base_fn(users)
        scores.append(minmax_rows(raw_ease(users).astype(np.float32)))
        return scores

    return base_with_ease


def candidate_batch(
    users,
    profile,
    base_fn,
    auxiliary_fn,
    candidate_k,
    ease_mode,
    userknn_mode,
):
    base = base_fn(users)
    rows = profile[users]
    candidate_sets = [set() for _ in users]
    generator_count = 5 if ease_mode == "candidate" else 4
    for scores in base[:generator_count]:
        masked = scores.copy()
        mask_seen(masked, rows)
        top = np.argpartition(
            -masked, min(candidate_k, N_ITEMS - 1), axis=1
        )[:, :candidate_k]
        for row in range(len(users)):
            candidate_sets[row].update(top[row].tolist())
    auxiliary = auxiliary_fn(users)
    if userknn_mode == "candidate":
        userknn_scores = auxiliary[-1].copy()
        mask_seen(userknn_scores, rows)
        top = np.argpartition(
            -userknn_scores, min(candidate_k, N_ITEMS - 1), axis=1
        )[:, :candidate_k]
        for row in range(len(users)):
            candidate_sets[row].update(top[row].tolist())
    return base, auxiliary, candidate_sets


def enhanced_features(base, auxiliary, context):
    all_scores = np.column_stack((base, auxiliary))
    base_pairs = [
        base[:, left] * base[:, right]
        for left in range(5)
        for right in range(left + 1, 5)
    ]
    cross_pairs = [
        base[:, left] * auxiliary[:, right]
        for left in range(5)
        for right in range(4)
    ]
    repeated_context = np.repeat(context[None, :], len(base), axis=0)
    features = np.column_stack(
        [all_scores] + base_pairs + cross_pairs + [repeated_context]
    ).astype(np.float32)
    if not np.isfinite(features).all():
        raise FloatingPointError("Enhanced reranker received non-finite features")
    return features


def cache_training_pairs(
    users, gt, profile, base_fn, auxiliary_fn, contexts, args
):
    rng = np.random.default_rng(args.seed)
    positive_parts, negative_parts = [], []
    coverage_hits = coverage_total = 0
    for start in range(0, len(users), args.batch_users):
        batch_users = users[start : start + args.batch_users]
        base, auxiliary, candidates = candidate_batch(
            batch_users,
            profile,
            base_fn,
            auxiliary_fn,
            args.candidate_k,
            args.ease_mode,
            args.userknn_mode,
        )
        for row, user in enumerate(batch_users):
            candidate = np.fromiter(candidates[row], dtype=np.int32)
            truth = set(gt[int(user)])
            positive = np.array(
                [item for item in candidate if int(item) in truth],
                dtype=np.int32,
            )
            negative = np.array(
                [item for item in candidate if int(item) not in truth],
                dtype=np.int32,
            )
            coverage_hits += len(positive)
            coverage_total += min(len(truth), K)
            if not len(positive) or not len(negative):
                continue
            take = min(len(negative), args.negatives * len(positive))
            hard_count = min(
                take, int(round(take * args.hard_ratio))
            )
            if hard_count:
                base_negative_all = np.column_stack(
                    [scores[row, negative] for scores in base]
                )
                mining_score = (
                    base_negative_all[:, :4] @ BASE_WEIGHTS
                    + args.ease_hard_weight * base_negative_all[:, 4]
                )
                hard_index = np.argpartition(
                    -mining_score, hard_count - 1
                )[:hard_count]
            else:
                hard_index = np.empty(0, dtype=np.int64)
            random_count = take - hard_count
            available_mask = np.ones(len(negative), dtype=bool)
            available_mask[hard_index] = False
            available_index = np.flatnonzero(available_mask)
            random_index = (
                rng.choice(available_index, random_count, replace=False)
                if random_count
                else np.empty(0, dtype=np.int64)
            )
            chosen_index = np.concatenate((hard_index, random_index))
            rng.shuffle(chosen_index)
            chosen = negative[chosen_index]
            positive = np.repeat(
                positive, int(np.ceil(take / len(positive)))
            )[:take]
            base_positive = np.column_stack(
                [scores[row, positive] for scores in base]
            )
            base_negative = np.column_stack(
                [scores[row, chosen] for scores in base]
            )
            aux_positive = np.column_stack(
                [scores[row, positive] for scores in auxiliary]
            )
            aux_negative = np.column_stack(
                [scores[row, chosen] for scores in auxiliary]
            )
            positive_parts.append(
                enhanced_features(
                    base_positive, aux_positive, contexts[int(user)]
                )
            )
            negative_parts.append(
                enhanced_features(
                    base_negative, aux_negative, contexts[int(user)]
                )
            )
        completed = min(start + args.batch_users, len(users))
        if completed % 1600 < args.batch_users:
            print(f"[cache] users={completed:,}/{len(users):,}")
    positive = np.concatenate(positive_parts)
    negative = np.concatenate(negative_parts)
    coverage = coverage_hits / max(coverage_total, 1)
    print(
        f"[cache] pairs={len(positive):,} "
        f"candidate_recall={coverage:.5f} "
        f"hard_ratio={args.hard_ratio:.2f}"
    )
    return positive, negative


def fit(model, positive, negative, args, device):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(positive))
        losses = []
        for start in range(0, len(order), args.train_batch):
            index = order[start : start + args.train_batch]
            pos = torch.from_numpy(positive[index]).to(device)
            neg = torch.from_numpy(negative[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.softplus(model(neg) - model(pos)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f"[reranker] epoch={epoch} loss={np.mean(losses):.5f}")


def recommend(
    model, users, gt, profile, base_fn, auxiliary_fn, contexts, args, device
):
    reranked, baseline = {}, {}
    coverage_hits = coverage_total = 0
    model.eval()
    for start in range(0, len(users), args.batch_users):
        batch_users = users[start : start + args.batch_users]
        base, auxiliary, candidates = candidate_batch(
            batch_users,
            profile,
            base_fn,
            auxiliary_fn,
            args.candidate_k,
            args.ease_mode,
            args.userknn_mode,
        )
        for row, user in enumerate(batch_users):
            candidate = np.fromiter(candidates[row], dtype=np.int32)
            base_values = np.column_stack(
                [scores[row, candidate] for scores in base]
            )
            auxiliary_values = np.column_stack(
                [scores[row, candidate] for scores in auxiliary]
            )
            features = enhanced_features(
                base_values, auxiliary_values, contexts[int(user)]
            )
            with torch.no_grad():
                values = model(
                    torch.from_numpy(features).to(device)
                ).cpu().numpy()
            reranked[int(user)] = candidate[
                np.argsort(-values)[:K]
            ].tolist()
            # Baseline remains the prior four-model weighted sum. EASE has
            # zero baseline weight so the comparison isolates reranking gain.
            baseline_score = base_values[:, :4] @ BASE_WEIGHTS
            baseline[int(user)] = candidate[
                np.argsort(-baseline_score)[:K]
            ].tolist()
            truth = set(gt[int(user)])
            coverage_hits += len(set(candidate.tolist()) & truth)
            coverage_total += min(len(truth), K)
    print(
        f"[candidate] Recall@{args.candidate_k}="
        f"{coverage_hits / max(coverage_total, 1):.5f}"
    )
    return reranked, baseline


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ease-checkpoint", type=Path)
    parser.add_argument(
        "--ease-mode",
        choices=("candidate", "feature"),
        default="candidate",
        help="candidate: EASE also adds candidates; feature: reranking only",
    )
    parser.add_argument("--candidate-k", type=int, default=200)
    parser.add_argument(
        "--tune-candidate-k",
        action="store_true",
        help="Compare candidate-k 100, 150, 200, 250, and 300",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--negatives", type=int, default=20)
    parser.add_argument(
        "--hard-ratio",
        type=float,
        default=0.0,
        help="Fraction of negatives mined from high base-model scores",
    )
    parser.add_argument(
        "--ease-hard-weight",
        type=float,
        default=0.2,
        help="EASE contribution when ranking hard negatives",
    )
    parser.add_argument("--batch-users", type=int, default=128)
    parser.add_argument("--train-batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--review-features", type=int, default=30_000)
    parser.add_argument("--als-factors", type=int, default=32)
    parser.add_argument("--userknn-neighbors", type=int, default=750)
    parser.add_argument("--userknn-iuf-power", type=float, default=0.40)
    parser.add_argument("--userknn-jobs", type=int, default=-1)
    parser.add_argument(
        "--userknn-mode",
        choices=("feature", "candidate"),
        default="feature",
        help="candidate also adds UserKNN top items to the candidate union",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=MODES, default="random")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-submit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 <= args.hard_ratio <= 1.0:
        raise ValueError("--hard-ratio must be between 0 and 1")
    seed_everything(args.seed)
    device = choose_device(args.device)
    train = load_train()
    train_part, validation = split_per_user(train, mode=args.split)
    gt = gt_from_df(validation)
    order = load_user_order()
    item_features = build_item_features(60_000, 2)
    checkpoint = args.checkpoint or find_v1_checkpoint(submit=False)
    profile, raw_base_fn = build_base_models(
        train_part, order, checkpoint, item_features, args, device
    )
    base_fn = add_ease_to_base(train_part, raw_base_fn, args)
    auxiliary_fn = build_auxiliary_models(
        train_part, profile, args, device
    )
    contexts = user_context(train_part)

    users = np.array(sorted(gt), dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(users)
    cut = len(users) // 2
    gate_users, eval_users = users[:cut], users[cut:]

    eval_gt = {int(user): gt[int(user)] for user in eval_users}
    candidate_values = (
        (100, 150, 200, 250, 300)
        if args.tune_candidate_k
        else (args.candidate_k,)
    )
    best = None
    summary = []
    for candidate_k in candidate_values:
        args.candidate_k = candidate_k
        seed_everything(args.seed)
        print(f"[candidate-k-setting] candidate_k={candidate_k}")
        positive, negative = cache_training_pairs(
            gate_users,
            gt,
            profile,
            base_fn,
            auxiliary_fn,
            contexts,
            args,
        )
        model = EnhancedReranker().to(device)
        fit(model, positive, negative, args, device)
        reranked, baseline = recommend(
            model,
            eval_users,
            gt,
            profile,
            base_fn,
            auxiliary_fn,
            contexts,
            args,
            device,
        )
        base_result = recall_at_k(baseline, eval_gt)
        result = recall_at_k(reranked, eval_gt)
        print(f"[baseline-same-users] Recall@20={base_result:.5f}")
        print(
            f"[validation] candidate_k={candidate_k} "
            f"Enhanced-Reranker Recall@20={result:.5f} "
            f"users={len(eval_users):,}"
        )
        summary.append((candidate_k, result))
        if best is None or result > best[0]:
            best = (
                result,
                candidate_k,
                base_result,
                {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
            )
        del model, positive, negative, reranked, baseline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("[candidate-k-summary] " + " ".join(
        f"k={candidate_k}:{result:.5f}"
        for candidate_k, result in summary
    ))
    result, best_candidate_k, base_result, best_state = best
    print(
        f"[best-candidate-k] candidate_k={best_candidate_k} "
        f"Recall@20={result:.5f}"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "candidate_k": best_candidate_k,
            "validation": result,
            "baseline_same_users": base_result,
        },
        OUTPUT_DIR / "zobbo0408_ease_enhanced_reranker_validation.pt",
    )


if __name__ == "__main__":
    main()
