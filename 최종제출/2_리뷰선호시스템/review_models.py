"""Model components for the review-preference system (run_review_system.py).

Only competition-provided interactions and metadata are consumed here.
"""
from __future__ import annotations

import gc
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class SimpleXConfig:
    dim: int = 64
    max_history: int = 100
    gamma: float = 0.5
    margin: float = 0.4
    negative_weight: float = 300.0
    negatives: int = 100
    epochs: int = 40
    batch_size: int = 2048
    lr: float = 1e-3
    dropout: float = 0.1
    seed: int = 42


class SimpleX(nn.Module):
    def __init__(self, n_users: int, n_items: int, cfg: SimpleXConfig):
        super().__init__()
        self.n_items, self.pad = n_items, n_items
        self.gamma, self.margin, self.negative_weight = (
            cfg.gamma, cfg.margin, cfg.negative_weight
        )
        self.user_embedding = nn.Embedding(n_users, cfg.dim)
        self.item_embedding = nn.Embedding(n_items + 1, cfg.dim, padding_idx=n_items)
        self.history_map = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        nn.init.xavier_normal_(self.user_embedding.weight)
        nn.init.xavier_normal_(self.item_embedding.weight[:-1])
        nn.init.xavier_normal_(self.history_map.weight)
        with torch.no_grad():
            self.item_embedding.weight[self.pad].zero_()

    def users(self, u, history, lengths, dropout=False):
        pooled = self.item_embedding(history).sum(1) / lengths.clamp_min(1).unsqueeze(1)
        z = self.gamma * self.user_embedding(u) + (1 - self.gamma) * self.history_map(pooled)
        return self.dropout(z) if dropout else z

    def loss(self, u, pos, neg, history, lengths):
        zu = F.normalize(self.users(u, history, lengths, True), dim=1)
        zp = F.normalize(self.item_embedding(pos), dim=1)
        zn = F.normalize(self.item_embedding(neg), dim=2)
        positive = 1 - (zu * zp).sum(1)
        negative = F.relu(torch.einsum("bd,bnd->bn", zu, zn) - self.margin)
        return positive.mean() + self.negative_weight * negative.mean()

    @torch.inference_mode()
    def score(self, users, histories, lengths):
        device = self.user_embedding.weight.device
        u = torch.as_tensor(users, dtype=torch.long, device=device)
        zu = F.normalize(self.users(u, histories[u], lengths[u], False), dim=1)
        zi = F.normalize(self.item_embedding.weight[: self.n_items], dim=1)
        return (zu @ zi.T).float().cpu().numpy()


def _seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def history_tensors(df, n_users: int, n_items: int, max_history: int, device):
    ordered = df.sort_values(["user_id", "timestamp"], ascending=[True, False], kind="stable")
    h = np.full((n_users, max_history), n_items, np.int64)
    n = np.zeros(n_users, np.int64)
    for user, group in ordered.groupby("user_id", sort=False):
        values = group.item_id.to_numpy(np.int64)[:max_history]
        h[int(user), :len(values)], n[int(user)] = values, len(values)
    return torch.as_tensor(h, device=device), torch.as_tensor(n, device=device)


def fit_simplex(df, n_users: int, n_items: int, cfg: SimpleXConfig, device):
    _seed(cfg.seed)
    model = SimpleX(n_users, n_items, cfg).to(device)
    histories, lengths = history_tensors(df, n_users, n_items, cfg.max_history, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    users = df.user_id.to_numpy(np.int64)
    items = df.item_id.to_numpy(np.int64)
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(df)); total = count = 0
        model.train()
        for start in range(0, len(order), cfg.batch_size):
            ix = order[start:start + cfg.batch_size]
            u = torch.as_tensor(users[ix], dtype=torch.long, device=device)
            p = torch.as_tensor(items[ix], dtype=torch.long, device=device)
            bh = histories[u]; bl = lengths[u]
            neg = torch.randint(0, n_items, (len(ix), cfg.negatives), device=device)
            bad = (neg.unsqueeze(2) == bh.unsqueeze(1)).any(2)
            while bool(bad.any()):
                neg[bad] = torch.randint(0, n_items, (int(bad.sum()),), device=device)
                bad = (neg.unsqueeze(2) == bh.unsqueeze(1)).any(2)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(u, p, neg, bh, bl)
            loss.backward(); optimizer.step()
            total += float(loss.detach()); count += 1
        print(f"[simplex] epoch={epoch}/{cfg.epochs} loss={total/max(count,1):.5f}")
    model.eval()
    return model, histories, lengths


def save_simplex(path: Path, model, histories, lengths, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "histories": histories.cpu(), "lengths": lengths.cpu(),
        "config": asdict(cfg),
    }, path)


def load_simplex(path: Path, n_users: int, n_items: int, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SimpleXConfig(**state["config"])
    model = SimpleX(n_users, n_items, cfg).to(device)
    model.load_state_dict(state["state"]); model.eval()
    return model, state["histories"].to(device), state["lengths"].to(device), cfg


class CrossNetMix(nn.Module):
    """Low-rank mixture-of-experts cross layer from DCN-V2."""
    def __init__(self, dim: int, rank: int, experts: int):
        super().__init__()
        self.u = nn.Parameter(torch.empty(experts, dim, rank))
        self.v = nn.Parameter(torch.empty(experts, rank, dim))
        self.c = nn.Parameter(torch.zeros(experts, rank))
        self.b = nn.Parameter(torch.zeros(experts, dim))
        self.gates = nn.ModuleList([nn.Linear(dim, 1, bias=False) for _ in range(experts)])
        nn.init.xavier_uniform_(self.u); nn.init.xavier_uniform_(self.v)

    def forward(self, x0, x):
        outputs = []
        for e, gate in enumerate(self.gates):
            z = torch.tanh(x @ self.v[e].T + self.c[e])
            z = z @ self.u[e].T + self.b[e]
            outputs.append(x0 * z + x)
        weights = torch.softmax(torch.cat([g(x) for g in self.gates], 1), 1)
        return (torch.stack(outputs, 1) * weights.unsqueeze(2)).sum(1)


class DCNv2(nn.Module):
    def __init__(self, dim: int, hidden=(256, 128), cross_layers=2, rank=32, experts=4):
        super().__init__()
        self.cross = nn.ModuleList([CrossNetMix(dim, rank, experts) for _ in range(cross_layers)])
        deep, current = [], dim
        for width in hidden:
            deep += [nn.Linear(current, width), nn.ReLU(), nn.Dropout(0.15)]
            current = width
        self.deep = nn.Sequential(*deep)
        self.head = nn.Linear(dim + current, 1)

    def forward(self, x):
        cross = x
        for layer in self.cross:
            cross = layer(x, cross)
        return self.head(torch.cat([cross, self.deep(x)], 1)).squeeze(1)


class Standardizer:
    def fit(self, arrays):
        x = np.concatenate(arrays).astype(np.float64)
        self.mean = np.nanmean(x, 0).astype(np.float32)
        self.std = np.nanstd(x, 0).astype(np.float32)
        self.std[self.std < 1e-5] = 1.0
        return self

    def transform(self, x):
        z = (np.nan_to_num(x, nan=0., posinf=0., neginf=0.) - self.mean) / self.std
        return np.clip(z, -8, 8).astype(np.float32)


def _iter_chunks(paths, features, prep, drop_users, batch_size, shuffle_seed):
    rng = np.random.default_rng(shuffle_seed)
    for path in paths:
        frame = pd.read_pickle(path)
        if drop_users is not None:
            frame = frame[~np.isin(frame.user_id.to_numpy(), drop_users)]
        order = rng.permutation(len(frame))
        for start in range(0, len(order), batch_size):
            q = order[start:start + batch_size]
            yield prep.transform(frame.iloc[q][features].to_numpy(np.float32)), frame.iloc[q].y.to_numpy(np.float32)
        del frame; gc.collect()


def train_dcn(name: str, paths, features, val_users, model_dir: Path, seeds=(42, 43, 44), epochs=6, batch_size=8192):
    out = model_dir / name; out.mkdir(parents=True, exist_ok=True)
    prep_path = out / "prep.pkl"
    if prep_path.exists():
        prep = pd.read_pickle(prep_path)
    else:
        samples = []
        for p in paths[:4]:
            f = pd.read_pickle(p)
            f = f[~np.isin(f.user_id.to_numpy(), val_users)]
            samples.append(f[features].sample(min(100_000, len(f)), random_state=42).to_numpy(np.float32))
        prep = Standardizer().fit(samples); pd.to_pickle(prep, prep_path)
        del samples
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    val = pd.read_pickle(paths[0]); val = val[np.isin(val.user_id.to_numpy(), val_users)]
    xv = torch.as_tensor(prep.transform(val[features].to_numpy(np.float32)), device=device)
    yv = torch.as_tensor(val.y.to_numpy(np.float32), device=device)
    del val
    for seed in seeds:
        path = out / f"seed{seed}.pt"
        model = DCNv2(len(features)).to(device)
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True)); model.eval(); models.append(model); continue
        _seed(seed); optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
        best, state, stale = float("inf"), None, 0
        for epoch in range(1, epochs + 1):
            model.train(); total = count = 0
            for x, y in _iter_chunks(paths, features, prep, val_users, batch_size, seed + epoch):
                x = torch.as_tensor(x, device=device); y = torch.as_tensor(y, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x), y)
                loss.backward(); optimizer.step(); total += float(loss.detach()) * len(y); count += len(y)
            model.eval()
            with torch.inference_mode():
                vl = float(F.binary_cross_entropy_with_logits(model(xv), yv))
            print(f"[dcn-v2] seed={seed} epoch={epoch}/{epochs} train={total/max(count,1):.5f} val={vl:.5f}")
            if vl < best - 1e-5:
                best, state, stale = vl, {k:v.detach().cpu() for k,v in model.state_dict().items()}, 0
            else:
                stale += 1
                if stale >= 2: break
        model.load_state_dict(state); torch.save(state, path); model.eval(); models.append(model)
    return prep, models


@torch.inference_mode()
def predict_dcn(bundle, frame, features, batch_size=131072):
    prep, models = bundle; device = next(models[0].parameters()).device
    out = np.zeros(len(frame), np.float32)
    for start in range(0, len(frame), batch_size):
        end = min(start + batch_size, len(frame))
        x = torch.as_tensor(prep.transform(frame.iloc[start:end][features].to_numpy(np.float32)), device=device)
        values = [torch.sigmoid(m(x)).cpu().numpy() for m in models]
        out[start:end] = np.mean(values, 0)
    return out


def train_catboost(
    name: str,
    paths,
    features,
    val_users,
    model_dir: Path,
    seeds=(42, 43),
    keep_negative=0.50,
):
    """Memory-bounded CatBoost training with a second negative subsample."""
    try:
        from catboost import CatBoostClassifier, Pool
    except ImportError as error:
        raise RuntimeError("CatBoost is required: python -m pip install catboost") from error
    out = model_dir / name; out.mkdir(parents=True, exist_ok=True)
    existing = [out / f"seed{seed}.cbm" for seed in seeds]
    if all(path.exists() for path in existing):
        models = []
        for path in existing:
            model = CatBoostClassifier(); model.load_model(str(path)); models.append(model)
        return models

    rng = np.random.default_rng(7)
    xs, ys, xv, yv = [], [], [], []
    for index, path in enumerate(paths):
        frame = pd.read_pickle(path)
        is_val = np.isin(frame.user_id.to_numpy(), val_users)
        if index == 0 and is_val.any():
            xv.append(frame.loc[is_val, features].to_numpy(np.float32))
            yv.append(frame.loc[is_val, "y"].to_numpy(np.int8))
        frame = frame.loc[~is_val]
        keep = (frame.y.to_numpy() == 1) | (rng.random(len(frame)) < keep_negative)
        frame = frame.loc[keep]
        xs.append(frame[features].to_numpy(np.float32)); ys.append(frame.y.to_numpy(np.int8))
        del frame; gc.collect()
    x, y = np.concatenate(xs), np.concatenate(ys); del xs, ys
    validation = Pool(np.concatenate(xv), np.concatenate(yv)) if xv else None
    train = Pool(x, y); del x, y, xv, yv
    params = dict(
        loss_function="Logloss", eval_metric="Logloss", learning_rate=.06,
        depth=8, l2_leaf_reg=10, border_count=254, iterations=6000,
        od_type="Iter", od_wait=150, use_best_model=True,
        task_type="GPU" if torch.cuda.is_available() else "CPU",
        thread_count=12, verbose=500,
    )
    if torch.cuda.is_available(): params["devices"] = "0"
    models = []
    for seed, path in zip(seeds, existing):
        model = CatBoostClassifier(**params, random_seed=seed)
        model.fit(train, eval_set=validation)
        model.save_model(str(path)); models.append(model)
        print(f"[catboost] seed={seed} trees={model.tree_count_}")
    del train, validation; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return models


def predict_catboost(models, frame, features, batch_size=1_000_000):
    result = np.zeros(len(frame), np.float64)
    for start in range(0, len(frame), batch_size):
        end = min(start + batch_size, len(frame))
        x = frame.iloc[start:end][features].to_numpy(np.float32)
        for model in models:
            result[start:end] += model.predict_proba(x, thread_count=12)[:, 1] / len(models)
    return result.astype(np.float32)

