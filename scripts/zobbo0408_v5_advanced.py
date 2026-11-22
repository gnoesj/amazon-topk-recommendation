"""Advanced second-stage ranking components for Interacted Ranker v5.

The module implements four source-specialist XGBoost experts, a two-pass
binary gate with dynamic hard-negative mining, and a small PRM-style
self-attention residual reranker over the gate's Top-100 candidates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _rank(groups, values):
    return pd.Series(values).groupby(groups, sort=False).rank(
        ascending=False, method="first",
    ).to_numpy(np.float32)


def _train_booster(x, y, users, rounds, early_stop, seed=42, weights=None):
    valid = (users.astype(np.int64) * 2654435761 % 10) == 0
    if not valid.any() or valid.all():
        valid = np.arange(len(users)) % 10 == 0
    # QuantileDMatrix stores histogram bins instead of retaining another full
    # dense float matrix.  This is important for the six-fold expanded data.
    if weights is None:
        weights = np.ones(len(y), np.float32)
    train = xgb.QuantileDMatrix(x[~valid], label=y[~valid], weight=weights[~valid], max_bin=128)
    validation = xgb.QuantileDMatrix(
        x[valid], label=y[valid], weight=weights[valid], max_bin=128, ref=train,
    )
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "tree_method": "hist", "device": "cuda" if torch.cuda.is_available() else "cpu",
        "max_depth": 7, "eta": .045, "min_child_weight": 20,
        "subsample": .85, "colsample_bytree": .90, "max_bin": 128,
        "lambda": 4.0, "alpha": .2, "seed": seed, "nthread": 6,
    }
    model = xgb.train(
        params, train, rounds, evals=[(validation, "valid")],
        early_stopping_rounds=early_stop, verbose_eval=False,
    )
    return model, model.best_iteration + 1


def _predict(model, trees, values, chunk=500_000):
    result = np.empty(len(values), np.float32)
    for start in range(0, len(values), chunk):
        end = min(start + chunk, len(values))
        result[start:end] = model.predict(
            xgb.DMatrix(values[start:end]), iteration_range=(0, trees),
        )
    return result


class ExpandedMLP(nn.Module):
    """Direct Sean-style learner for all expanded candidate features."""

    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(.15),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.10),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1),
        )

    def forward(self, values):
        return self.network(values).squeeze(-1)


def _feature_stats(values, indices, chunk=100_000):
    total = np.zeros(values.shape[1], np.float64)
    total_sq = np.zeros(values.shape[1], np.float64); count = 0
    for start in range(0, len(indices), chunk):
        block = values[indices[start:start + chunk]].astype(np.float32, copy=False)
        total += block.sum(0, dtype=np.float64)
        total_sq += np.square(block, dtype=np.float64).sum(0)
        count += len(block)
    mean = (total / max(count, 1)).astype(np.float32)
    variance = np.maximum(total_sq / max(count, 1) - np.square(mean, dtype=np.float64), 0)
    std = np.sqrt(variance).astype(np.float32); std[std < 1e-5] = 1
    return mean, std


def _fit_expanded_mlp(values, labels, users, args, weights=None):
    """Train without constructing a normalized copy of the full matrix."""
    valid = (users.astype(np.int64) * 2654435761 % 10) == 0
    train_idx = np.flatnonzero(~valid).astype(np.int32)
    valid_idx = np.flatnonzero(valid).astype(np.int32)
    if weights is None:
        weights = np.ones(len(labels), np.float32)
    mean, std = _feature_stats(values, train_idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExpandedMLP(values.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.expanded_mlp_lr, weight_decay=1e-4)
    positives = max(float(labels[train_idx].sum()), 1.0)
    pos_weight = torch.tensor(
        min((len(train_idx) - positives) / positives, 30.0), device=device,
    )
    best_loss = float("inf"); best_state = None; stale = 0
    rng = np.random.default_rng(42)
    for epoch in range(1, args.expanded_mlp_epochs + 1):
        model.train(); permutation = rng.permutation(train_idx).astype(np.int32)
        total = count = 0
        for start in range(0, len(permutation), args.expanded_mlp_batch):
            rows = permutation[start:start + args.expanded_mlp_batch]
            batch = np.clip((values[rows] - mean) / std, -8, 8).astype(np.float32)
            bx = torch.from_numpy(batch).to(device)
            by = torch.from_numpy(labels[rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            raw_loss = nn.functional.binary_cross_entropy_with_logits(
                model(bx), by, pos_weight=pos_weight, reduction="none",
            )
            bw = torch.from_numpy(weights[rows]).to(device)
            loss = (raw_loss * bw).sum() / bw.sum().clamp_min(1)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            total += float(loss.detach()) * len(rows); count += len(rows)
            del bx, by, batch
        model.eval(); valid_total = valid_count = 0
        with torch.inference_mode():
            for start in range(0, len(valid_idx), args.expanded_mlp_batch * 2):
                rows = valid_idx[start:start + args.expanded_mlp_batch * 2]
                batch = np.clip((values[rows] - mean) / std, -8, 8).astype(np.float32)
                bx = torch.from_numpy(batch).to(device); by = torch.from_numpy(labels[rows]).to(device)
                raw_loss = nn.functional.binary_cross_entropy_with_logits(
                    model(bx), by, pos_weight=pos_weight, reduction="none",
                )
                bw = torch.from_numpy(weights[rows]).to(device)
                loss = (raw_loss * bw).sum() / bw.sum().clamp_min(1)
                valid_total += float(loss) * len(rows); valid_count += len(rows)
                del bx, by, batch
        valid_loss = valid_total / max(valid_count, 1)
        print(
            f"[expanded-mlp] epoch={epoch}/{args.expanded_mlp_epochs} "
            f"train={total/max(count,1):.5f} valid={valid_loss:.5f}", flush=True,
        )
        if valid_loss < best_loss - 1e-5:
            best_loss = valid_loss
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.expanded_mlp_patience:
                break
        del permutation
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, mean, std


@torch.inference_mode()
def _expanded_predict(model, mean, std, values, chunk=100_000):
    result = np.empty(len(values), np.float32)
    device = next(model.parameters()).device
    for start in range(0, len(values), chunk):
        end = min(start + chunk, len(values))
        batch = np.clip((values[start:end] - mean) / std, -8, 8).astype(np.float32)
        result[start:end] = torch.sigmoid(model(torch.from_numpy(batch).to(device))).cpu().numpy()
        del batch
    return result


class ContextResidualNet(nn.Module):
    def __init__(self, input_dim, model_dim=64, heads=4, layers=2, dropout=.15):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, model_dim), nn.LayerNorm(model_dim), nn.GELU())
        block = nn.TransformerEncoderLayer(
            model_dim, heads, model_dim * 2, dropout, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(block, layers)
        self.position = nn.Embedding(100, model_dim)
        self.head = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, 1))

    def forward(self, x, mask):
        positions = torch.arange(x.shape[1], device=x.device)
        hidden = self.project(x) + self.position(positions)[None, :, :]
        hidden = self.encoder(hidden, src_key_padding_mask=~mask)
        return self.head(hidden).squeeze(-1)


def _sequence_arrays(values, labels, base_score, groups, max_groups, seed=42):
    frame = pd.DataFrame({"group": groups, "row": np.arange(len(groups)), "score": base_score})
    grouped = list(frame.groupby("group", sort=False).groups.items())
    if len(grouped) > max_groups:
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(len(grouped), max_groups, replace=False).tolist())
        grouped = [value for index, value in enumerate(grouped) if index in chosen]
    n, width, dim = len(grouped), 100, values.shape[1]
    x = np.zeros((n, width, dim), np.float16)
    y = np.zeros((n, width), np.float32)
    score = np.full((n, width), 1e-5, np.float32)
    mask = np.zeros((n, width), bool)
    for index, (_, rows) in enumerate(grouped):
        rows = np.asarray(rows, np.int64)
        rows = rows[np.argsort(-base_score[rows], kind="stable")[:width]]
        length = len(rows)
        x[index, :length] = values[rows].astype(np.float16)
        y[index, :length] = labels[rows]
        score[index, :length] = np.clip(base_score[rows], 1e-5, 1 - 1e-5)
        mask[index, :length] = True
    return x, y, score, mask


def _fit_context(values, labels, base_score, groups, args):
    x, y, score, mask = _sequence_arrays(
        values, labels, base_score, groups, args.context_max_groups,
    )
    # Streaming statistics avoid materialising both a full float32 copy of x
    # and another x[mask] copy (several GB at 20k x 100 candidates).
    dim = x.shape[2]
    total = np.zeros(dim, np.float64); total_sq = np.zeros(dim, np.float64); count = 0
    stat_chunk = 256
    for start in range(0, len(x), stat_chunk):
        end = min(start + stat_chunk, len(x))
        valid_values = x[start:end][mask[start:end]].astype(np.float32)
        total += valid_values.sum(0, dtype=np.float64)
        total_sq += np.square(valid_values, dtype=np.float64).sum(0)
        count += len(valid_values)
        del valid_values
    mean = (total / max(count, 1)).astype(np.float32)
    variance = np.maximum(total_sq / max(count, 1) - np.square(mean, dtype=np.float64), 0)
    std = np.sqrt(variance).astype(np.float32); std[std < 1e-5] = 1
    del total, total_sq, variance
    for start in range(0, len(x), stat_chunk):
        end = min(start + stat_chunk, len(x))
        normalized = np.clip((x[start:end].astype(np.float32) - mean) / std, -8, 8)
        x[start:end] = normalized.astype(np.float16)
        del normalized
    dataset = TensorDataset(
        torch.from_numpy(x), torch.from_numpy(y),
        torch.from_numpy(score), torch.from_numpy(mask),
    )
    loader = DataLoader(dataset, batch_size=args.context_batch, shuffle=True, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ContextResidualNet(
        values.shape[1], args.context_dim, args.context_heads,
        args.context_layers, args.context_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.context_lr, weight_decay=1e-4)
    for epoch in range(1, args.context_epochs + 1):
        model.train(); total = count = 0
        for bx, by, bs, bm in loader:
            bx = bx.float().to(device); by = by.to(device); bs = bs.to(device); bm = bm.to(device)
            optimizer.zero_grad(set_to_none=True)
            residual = model(bx, bm)
            initial = torch.logit(bs.clamp(1e-5, 1 - 1e-5))
            logits = initial + args.context_residual_scale * residual
            loss = nn.functional.binary_cross_entropy_with_logits(logits[bm], by[bm])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            total += float(loss.detach()) * int(bm.sum()); count += int(bm.sum())
        print(f"[context] epoch={epoch}/{args.context_epochs} loss={total/max(count,1):.5f}", flush=True)
    model.eval()
    return model, mean, std


@torch.inference_mode()
def _context_predict(model, mean, std, values, base_score, groups, scale, batch=128):
    result = base_score.astype(np.float32, copy=True)
    frame = pd.DataFrame({"group": groups, "row": np.arange(len(groups)), "score": base_score})
    sequences = []
    for _, rows in frame.groupby("group", sort=False).groups.items():
        rows = np.asarray(rows, np.int64)
        sequences.append(rows[np.argsort(-base_score[rows], kind="stable")[:100]])
    device = next(model.parameters()).device
    for start in range(0, len(sequences), batch):
        selected = sequences[start:start + batch]
        width, dim = 100, values.shape[1]
        x = np.zeros((len(selected), width, dim), np.float32)
        mask = np.zeros((len(selected), width), bool)
        score = np.full((len(selected), width), 1e-5, np.float32)
        for index, rows in enumerate(selected):
            length = len(rows); x[index, :length] = values[rows]
            mask[index, :length] = True; score[index, :length] = base_score[rows]
        x = np.clip((x - mean) / std, -8, 8)
        tx = torch.from_numpy(x).to(device); tm = torch.from_numpy(mask).to(device)
        residual = model(tx, tm).cpu().numpy()
        adjusted = 1 / (1 + np.exp(-(
            np.log(np.clip(score, 1e-5, 1 - 1e-5) / np.clip(1 - score, 1e-5, 1)) + scale * residual
        )))
        for index, rows in enumerate(selected):
            result[rows] = adjusted[index, :len(rows)]
    return result


@dataclass
class AdvancedBundle:
    experts: dict
    expert_trees: dict
    expanded_mlp: ExpandedMLP
    expanded_mean: np.ndarray
    expanded_std: np.ndarray
    gate: xgb.Booster
    gate_trees: int
    context: ContextResidualNet
    context_mean: np.ndarray
    context_std: np.ndarray
    columns: list[str]
    family_masks: dict[str, int]
    residual_scale: float

    def predict(self, base_features: pd.DataFrame, src, groups):
        base = base_features.reindex(columns=self.columns, fill_value=0).to_numpy(np.float32)
        expert_values = []
        for name in self.experts:
            expert_values.append(_predict(self.experts[name], self.expert_trees[name], base))
        expert_values.append(_expanded_predict(
            self.expanded_mlp, self.expanded_mean, self.expanded_std, base,
        ))
        expert = np.stack(expert_values, 1).astype(np.float32)
        gate_input = np.concatenate((base, expert), axis=1)
        score = _predict(self.gate, self.gate_trees, gate_input)
        return _context_predict(
            self.context, self.context_mean, self.context_std,
            gate_input, score, groups, self.residual_scale,
        )

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        for name, model in self.experts.items():
            model.save_model(directory / f"expert_{name}.json")
        torch.save({
            "state": {k: v.detach().cpu() for k, v in self.expanded_mlp.state_dict().items()},
            "input_dim": len(self.columns), "mean": self.expanded_mean, "std": self.expanded_std,
        }, directory / "expanded_mlp.pt")
        self.gate.save_model(directory / "gate_stage2.json")
        torch.save({
            "state": {k: v.detach().cpu() for k, v in self.context.state_dict().items()},
            "input_dim": len(self.context_mean),
            "mean": self.context_mean, "std": self.context_std,
        }, directory / "context.pt")
        (directory / "advanced.json").write_text(json.dumps({
            "columns": self.columns, "expert_trees": self.expert_trees,
            "gate_trees": self.gate_trees, "family_masks": self.family_masks,
            "residual_scale": self.residual_scale,
        }, indent=2))


def load_bundle(directory: Path, args):
    meta = json.loads((directory / "advanced.json").read_text())
    experts = {}
    for name in meta["expert_trees"]:
        model = xgb.Booster(); model.load_model(directory / f"expert_{name}.json"); experts[name] = model
    gate = xgb.Booster(); gate.load_model(directory / "gate_stage2.json")
    expanded_state = torch.load(directory / "expanded_mlp.pt", map_location="cpu", weights_only=False)
    expanded_mlp = ExpandedMLP(int(expanded_state["input_dim"]))
    expanded_mlp.load_state_dict(expanded_state["state"])
    state = torch.load(directory / "context.pt", map_location="cpu", weights_only=False)
    context = ContextResidualNet(
        state["input_dim"], args.context_dim, args.context_heads,
        args.context_layers, args.context_dropout,
    )
    context.load_state_dict(state["state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context.to(device).eval(); expanded_mlp.to(device).eval()
    return AdvancedBundle(
        experts, {k: int(v) for k, v in meta["expert_trees"].items()},
        expanded_mlp, np.asarray(expanded_state["mean"], np.float32),
        np.asarray(expanded_state["std"], np.float32),
        gate, int(meta["gate_trees"]), context,
        np.asarray(state["mean"], np.float32), np.asarray(state["std"], np.float32),
        list(meta["columns"]), {k: int(v) for k, v in meta["family_masks"].items()},
        float(meta["residual_scale"]),
    )


def train_bundle(frame, base_features: pd.DataFrame, family_masks, args, save_dir=None):
    columns = list(base_features.columns)
    base = base_features.to_numpy(np.float32)
    labels = frame.y.to_numpy(np.float32)
    users = frame.user_id.to_numpy(np.int32)
    src = frame.src.to_numpy(np.uint32)
    groups = (
        frame.eval_fold.to_numpy(np.int64) * 100_000 + users
        if "eval_fold" in frame else users.astype(np.int64)
    )
    # Recall@20-aligned row weights: every user's positives contribute equally;
    # false positives near the Top-20 boundary matter more than easy negatives.
    seed_score = base_features.filter(regex=r"^pred_").mean(1).to_numpy(np.float32)
    seed_rank = _rank(groups, seed_score)
    positives_per_group = pd.Series(labels).groupby(groups, sort=False).transform("sum").to_numpy(np.float32)
    recall_weights = np.where(
        labels > 0, 8.0 / np.maximum(positives_per_group, 1),
        np.where(seed_rank <= 20, 3.0, np.where(seed_rank <= 100, 1.0, .25)),
    ).astype(np.float32)
    recall_weights /= max(float(recall_weights.mean()), 1e-6)
    experts, trees, expert_values = {}, {}, []
    for index, (name, mask_value) in enumerate(family_masks.items()):
        active = (src & np.uint32(mask_value)) != 0
        selected = active | (labels == 1)
        selected_base = base if selected.all() else base[selected]
        selected_labels = labels if selected.all() else labels[selected]
        selected_users = users if selected.all() else users[selected]
        selected_weights = recall_weights if selected.all() else recall_weights[selected]
        model, count = _train_booster(
            selected_base, selected_labels, selected_users,
            args.expert_rounds, args.meta_early_stop, 42 + index, selected_weights,
        )
        del selected_base, selected_labels, selected_users
        experts[name], trees[name] = model, count
        expert_values.append(_predict(model, count, base))
        print(f"[expert] {name} rows={int(selected.sum()):,} trees={count}", flush=True)
    expanded_mlp, expanded_mean, expanded_std = _fit_expanded_mlp(
        base, labels, users, args, recall_weights,
    )
    expert_values.append(_expanded_predict(expanded_mlp, expanded_mean, expanded_std, base))
    print(f"[expert] expanded_mlp rows={len(base):,}", flush=True)
    expert = np.stack(expert_values, 1).astype(np.float32)
    gate_input = np.concatenate((base, expert), axis=1)

    stage1, stage1_trees = _train_booster(
        gate_input, labels, users, args.meta_rounds, args.meta_early_stop, 77, recall_weights,
    )
    stage1_score = _predict(stage1, stage1_trees, gate_input)
    rank = _rank(groups, stage1_score)
    # Second pass concentrates on actual OOF mistakes but retains semi-hard and
    # random candidates to reduce false-negative overfitting.
    random = ((frame.item_id.to_numpy(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(48)) / 65536.0
    selected = (
        (labels == 1) | (rank <= args.stage2_hard) |
        ((rank > args.stage2_hard) & (rank <= args.stage2_semi)) |
        (random < args.stage2_random_rate)
    )
    gate, gate_trees = _train_booster(
        gate_input[selected], labels[selected], users[selected],
        args.meta_rounds, args.meta_early_stop, 88, recall_weights[selected],
    )
    gate_score = _predict(gate, gate_trees, gate_input)
    print(
        f"[hard-negative-stage2] rows={int(selected.sum()):,}/{len(frame):,} "
        f"hard<={args.stage2_hard} semi<={args.stage2_semi}", flush=True,
    )
    context, mean, std = _fit_context(
        gate_input, labels, gate_score, groups, args,
    )
    bundle = AdvancedBundle(
        experts, trees, expanded_mlp, expanded_mean, expanded_std,
        gate, gate_trees, context, mean, std,
        columns, {k: int(v) for k, v in family_masks.items()},
        args.context_residual_scale,
    )
    if save_dir is not None:
        bundle.save(save_dir)
    return bundle
