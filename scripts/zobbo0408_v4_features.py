"""Feature and candidate extensions for Interacted Ranker v4.

Only competition-provided interactions, metadata, reviews and image URLs are
used.  Ordering features are deliberately isolated because they are a
competition-specific dataset artifact rather than a generally transferable
user attribute.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.config import N_ITEMS, N_USERS
from src.data import to_csr
from zobbo0408_v3_features import _load_order


ORDER_DISTANCES = (1, 2, 3, 5, 10, 30, 100)


def history_signature(history: pd.DataFrame) -> str:
    """Short deterministic cache key for one fold history."""
    cols = history[["user_id", "item_id"]]
    hashed = pd.util.hash_pandas_object(cols, index=False).to_numpy(np.uint64)
    digest = hashlib.blake2b(hashed.tobytes(), digest_size=8).hexdigest()
    return f"n{len(history)}_{digest}"


class StrongOrderingPack:
    """Exact signed-distance Ordering scores and an IDF-corrected candidate union.

    No hand-chosen distance decay is applied.  The rankers see every signed
    distance independently in all OOF folds and learn which offsets matter.
    The uniform aggregate is used only to obtain a high-recall Top-100 union.
    """

    def __init__(self, history: pd.DataFrame):
        self.X = to_csr(history).astype(np.float32)
        self.order, self.rank = _load_order()
        item_users = np.asarray((self.X > 0).sum(0)).ravel().astype(np.float32)
        self.idf = (np.log((N_USERS + 1.0) / (item_users + 1.0)) + 1.0).astype(np.float32)
        self.common = self._neighbor_common()

    def _neighbor_ids(self, users: np.ndarray, signed_distance: int):
        target = self.rank[users] + signed_distance
        valid = (target >= 0) & (target < N_USERS)
        neighbors = np.zeros(len(users), np.int32)
        neighbors[valid] = self.order[target[valid]]
        return neighbors, valid

    def _neighbor_common(self):
        common = np.zeros(N_USERS, np.float32)
        users = np.arange(N_USERS, dtype=np.int32)
        for distance in (-1, 1):
            neighbor, valid = self._neighbor_ids(users, distance)
            if valid.any():
                common[valid] += np.asarray(
                    self.X[valid].multiply(self.X[neighbor[valid]]).sum(1)
                ).ravel().astype(np.float32)
        return common

    def score_batch(self, users: np.ndarray):
        users = np.asarray(users, np.int32)
        exact: dict[str, np.ndarray] = {}
        aggregate = np.zeros((len(users), N_ITEMS), np.float32)
        repeat = np.zeros_like(aggregate, dtype=np.float32)
        for distance in ORDER_DISTANCES:
            for prefix, signed in (("m", -distance), ("p", distance)):
                neighbor, valid = self._neighbor_ids(users, signed)
                values = np.zeros((len(users), N_ITEMS), np.float32)
                if valid.any():
                    values[valid] = self.X[neighbor[valid]].toarray() * self.idf[None, :]
                name = f"ord_exact_{prefix}{distance}"
                exact[name] = values
                aggregate += values
                repeat += values > 0
        # Repetition across independent offsets is evidence, but there is no
        # manually imposed near/far decay.  Learned rankers get every raw offset.
        aggregate *= 1.0 + np.log1p(repeat)
        exact["ord_repeat_exact"] = repeat
        exact["s_order_v4"] = aggregate
        return exact


@dataclass(frozen=True)
class RecVAEConfig:
    hidden: int = 600
    latent: int = 200
    dropout: float = 0.5
    epochs: int = 20
    batch_size: int = 256
    lr: float = 5e-4
    beta: float = 0.01
    gamma: float = 0.005
    seed: int = 42


class _Rows(Dataset):
    def __init__(self, matrix: sp.csr_matrix, rows: np.ndarray):
        self.matrix, self.rows = matrix, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        return row, self.matrix.getrow(row).toarray().ravel().astype(np.float32)


class RecVAE(nn.Module):
    """Compact RecVAE with a frozen-posterior composite prior."""

    def __init__(self, n_items: int, cfg: RecVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(n_items, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, cfg.hidden),
            nn.LayerNorm(cfg.hidden), nn.SiLU(),
        )
        self.mu = nn.Linear(cfg.hidden, cfg.latent)
        self.logvar = nn.Linear(cfg.hidden, cfg.latent)
        self.decoder = nn.Linear(cfg.latent, n_items)
        self.prior_encoder = copy.deepcopy(self.encoder)
        self.prior_mu = copy.deepcopy(self.mu)
        self.prior_logvar = copy.deepcopy(self.logvar)
        self._freeze_prior()

    def _freeze_prior(self):
        for module in (self.prior_encoder, self.prior_mu, self.prior_logvar):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    @torch.no_grad()
    def update_prior(self):
        self.prior_encoder.load_state_dict(self.encoder.state_dict())
        self.prior_mu.load_state_dict(self.mu.state_dict())
        self.prior_logvar.load_state_dict(self.logvar.state_dict())
        self._freeze_prior()

    def encode(self, x, prior=False):
        x = F.normalize(x, dim=1)
        if prior:
            h = self.prior_encoder(x)
            return self.prior_mu(h), self.prior_logvar(h).clamp(-10, 10)
        h = self.encoder(x)
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    @staticmethod
    def _log_normal(z, mu, logvar):
        return -0.5 * (logvar + (z - mu).pow(2) / logvar.exp()).sum(1)

    def forward(self, x, sample=True):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return self.decoder(z), mu, logvar, z

    def loss(self, x, beta: float, gamma: float):
        logits, mu, logvar, z = self(x, sample=True)
        mll = -(F.log_softmax(logits, dim=1) * x).sum(1)
        log_q = self._log_normal(z, mu, logvar)
        with torch.no_grad():
            old_mu, old_logvar = self.encode(x, prior=True)
        zero = torch.zeros_like(mu)
        # RecVAE composite prior: standard, previous posterior and broad prior.
        prior_terms = torch.stack((
            np.log(0.15) + self._log_normal(z, zero, zero),
            np.log(0.75) + self._log_normal(z, old_mu, old_logvar),
            np.log(0.10) + self._log_normal(z, zero, zero + np.log(10.0)),
        ), dim=1)
        log_prior = torch.logsumexp(prior_terms, dim=1)
        interactions = x.sum(1).clamp_min(1.0)
        kl_weight = beta + gamma * interactions
        return (mll + kl_weight * (log_q - log_prior)).mean(), mll.mean(), (log_q - log_prior).mean()


class RecVAEBundle:
    def __init__(self, model: RecVAE, interaction: sp.csr_matrix, device):
        self.model, self.X, self.device = model, interaction, device

    def score(self, users: np.ndarray, matrix: sp.csr_matrix | None = None):
        source = self.X if matrix is None else matrix
        out = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(users), 256):
                batch = source[users[start:start + 256]].toarray().astype(np.float32)
                x = torch.from_numpy(batch).to(self.device)
                out.append(self.model(x, sample=False)[0].float().cpu().numpy())
        return np.concatenate(out, axis=0)


def fit_recvae(history: pd.DataFrame, cfg: RecVAEConfig, device):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    interaction = to_csr(history).astype(np.float32)
    rows = np.flatnonzero(np.diff(interaction.indptr) > 0).astype(np.int32)
    loader = DataLoader(
        _Rows(interaction, rows), batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    model = RecVAE(N_ITEMS, cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for epoch in range(1, cfg.epochs + 1):
        model.train(); total = mll_total = kl_total = count = 0
        for _, values in loader:
            x = values.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, mll, kl = model.loss(x, cfg.beta, cfg.gamma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            n = len(x); total += float(loss.detach()) * n
            mll_total += float(mll.detach()) * n; kl_total += float(kl.detach()) * n; count += n
        model.update_prior()
        print(
            f"[recvae] epoch={epoch}/{cfg.epochs} loss={total/max(count,1):.5f} "
            f"mll={mll_total/max(count,1):.5f} kl={kl_total/max(count,1):.5f}", flush=True,
        )
    model.eval()
    return RecVAEBundle(model, interaction, device)


def ensure_recvae(path: Path, history: pd.DataFrame, cfg: RecVAEConfig, device):
    interaction = to_csr(history).astype(np.float32)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        loaded_cfg = RecVAEConfig(**state["config"])
        model = RecVAE(N_ITEMS, loaded_cfg)
        model.load_state_dict(state["state"])
        model.to(device).eval()
        print(f"[recvae] loaded={path}", flush=True)
        return RecVAEBundle(model, interaction, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = fit_recvae(history, cfg, device)
    torch.save(
        {"state": {k: v.detach().cpu() for k, v in bundle.model.state_dict().items()},
         "config": asdict(cfg), "history_signature": history_signature(history)},
        path,
    )
    print(f"[recvae] saved={path}", flush=True)
    return bundle


def register_v4_sources(FT, contribution_prune=True):
    """Remove only demonstrably redundant nested/low-delta sources, then add V4."""
    if contribution_prune:
        # Smaller top-k variants are strict subsets of retained top-100 variants.
        nested = {"bpr_50", "lsa_50", "st_50", "gfcf_50", "ials_50", "vae_50"}
        # UserKNN had the smallest strict unique contribution in v3 analysis.
        low_delta = {"uknn_50"}
        FT.SOURCES[:] = [row for row in FT.SOURCES if row[0] not in nested | low_delta]
    additions = [
        ("ordering_v4_100", "s_order_v4", 100, True),
        ("recvae_50", "s_recvae", 50, False),
        ("recvae_100", "s_recvae", 100, False),
    ]
    names = {row[0] for row in FT.SOURCES}
    for row in additions:
        if row[0] not in names:
            FT.SOURCES.append(row)
    if len(FT.SOURCES) > 31:
        raise ValueError("Candidate source bitmask exceeds uint32 capacity")
    FT.BIT.clear(); FT.BIT.update({name: 1 << j for j, (name, *_) in enumerate(FT.SOURCES)})


class V4BuilderMixin:
    def configure_v4(self, freedom_state, simplex_bundle, recvae_bundle, ordering_pack):
        super().configure_v3(freedom_state, simplex_bundle)
        self.recvae_bundle = recvae_bundle
        self.ordering_v4 = ordering_pack
        return self

    def _scores(self, ub, Xb):
        scores = super()._scores(ub, Xb)
        scores["s_recvae"] = self.recvae_bundle.score(np.asarray(ub, np.int32), self.X)
        scores.update(self.ordering_v4.score_batch(np.asarray(ub, np.int32)))
        return scores

    def build(self, users, batch=512):
        frame = super().build(users, batch=batch)
        grouped = frame.groupby("user_id", sort=False)
        size = grouped.item_id.transform("size").to_numpy(np.float32)
        for column in ("s_recvae", "s_order_v4"):
            label = column[2:]
            frame[f"r_{label}"] = grouped[column].rank(ascending=False, method="first").to_numpy(np.float32)
            frame[f"z_{label}"] = frame[column].to_numpy(np.float32) / (
                grouped[column].transform("max").abs().to_numpy(np.float32) + 1e-9
            )
            frame[f"pct_{label}"] = frame[f"r_{label}"] / np.maximum(size, 1)
        source_names = [row[0] for row in self.SOURCES_REF]
        for name, feature in (("ordering_v4_100", "src_ordering_v4"),
                              ("recvae_50", "src_recvae_50"),
                              ("recvae_100", "src_recvae_100")):
            bit = np.uint32(1 << source_names.index(name))
            frame[feature] = ((frame.src.to_numpy(np.uint32) & bit) != 0).astype(np.float32)
        frame["ord_exact_common"] = self.ordering_v4.common[frame.user_id.to_numpy(np.int32)]
        return frame


def make_v4_builder(FT, V3Builder, contribution_prune=True):
    register_v4_sources(FT, contribution_prune=contribution_prune)

    class V4Builder(V4BuilderMixin, V3Builder):
        SOURCES_REF = FT.SOURCES

    return V4Builder


def release_bundle(bundle):
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
