"""Ablation-cleaned version of zobbo0408_xgb_fullranker.

Decisions from the 2026-11-18 leave-one-model-out experiment:

* Review-TFIDF is removed completely (not built and not ranked).
* LightGCN remains a candidate generator, but every LightGCN ranking feature
  and interaction is removed.
* Ordering, Content, ALS, EASE, SASRec, Metadata, and UserKNN remain active.

The original script is left untouched so prior experiments stay reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import zobbo0408_xgb_fullranker as ranker  # noqa: E402
from zobbo0408_ensemble import minmax_rows  # noqa: E402
from zobbo0408_feature5_ensemble import best_checkpoint  # noqa: E402
from zobbo0408_metadata_tower import (  # noqa: E402
    Config as MetadataConfig,
    MetadataTower,
    build_metadata,
    make_score as metadata_score,
)
from zobbo0408_sasrec import (  # noqa: E402
    Config as SASConfig,
    SASRec,
    build_sequences,
    score_fn as sasrec_score,
)
from zobbo0408_userknn import (  # noqa: E402
    find_neighbors as userknn_find_neighbors,
    neighbor_matrix as userknn_neighbor_matrix,
    popularity_prior as userknn_popularity_prior,
    score_fn as userknn_score_fn,
)


# Indices follow the documented 59-column layout in
# zobbo0408_ensemble_ablation.py.  LightGCN and Review columns include raw
# scores, all interactions, ranks, and the LightGCN source flag.
REMOVED_COLUMNS = np.array(
    sorted(
        {
            # LightGCN: candidate-only.
            1, 9, 13, 14, 15, 23, 24, 25, 26, 45, 54,
            # Review-TFIDF: removed completely.
            6, 20, 24, 28, 32, 36, 50,
        }
    ),
    dtype=np.int64,
)
KEEP_COLUMNS = np.array(
    [column for column in range(59) if column not in set(REMOVED_COLUMNS)],
    dtype=np.int64,
)
_original_full_features = ranker.full_features


def cleaned_full_features(base_values, auxiliary_values, context, candidate_k):
    """Build the prior 59 features, then retain only ablation-positive ones."""
    values = _original_full_features(
        base_values, auxiliary_values, context, candidate_k
    )
    return values[:, KEEP_COLUMNS]


def build_auxiliary_without_review(train_part, profile, args, device):
    """Build SASRec, Metadata, and UserKNN; Review is a zero placeholder.

    The placeholder preserves the established column positions while the
    corresponding Review columns are removed by ``cleaned_full_features``.
    """
    sas_checkpoint = best_checkpoint(
        "*_zobbo0408_sasrec_validation.pt",
        lambda value: value.get("config", {}).get("split") == args.split
        and value.get("config", {}).get("padding_fix", False),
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
    raw_sas = sasrec_score(sas_model, sequences, device, sas_config.max_len)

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
        sas = minmax_rows(raw_sas(users).astype(np.float32))
        metadata = minmax_rows(raw_metadata(users).astype(np.float32))
        userknn = minmax_rows(raw_userknn(users).astype(np.float32))
        # Review is deliberately not loaded or calculated.
        removed_review = np.zeros_like(sas, dtype=np.float32)
        return [sas, removed_review, metadata, userknn]

    return auxiliary


def main():
    print("[ablation-policy] removed=review")
    print("[ablation-policy] candidate_only=lightgcn")
    print(
        f"[ablation-policy] ranking_features=59->{len(KEEP_COLUMNS)} "
        f"removed_columns={REMOVED_COLUMNS.tolist()}"
    )
    ranker.full_features = cleaned_full_features
    ranker.build_auxiliary_models = build_auxiliary_without_review
    ranker.main()


if __name__ == "__main__":
    main()
