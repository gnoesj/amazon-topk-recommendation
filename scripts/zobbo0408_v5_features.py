"""Candidate-only extensions used by Interacted Ranker v5.

The L3AE implementation follows the V12 work by team member KwonYeongHun
(`origin/kwonyeonghun`, commit 0ea3876).  V5 intentionally reuses the strong
V3 rankers and supplies their predictions to a second-stage OOF binary
stacker; therefore the new L3AE columns are not added to the old rankers.

Only competition-provided item metadata is encoded.  The optional Qwen3
encoder is a public general-purpose pretrained model, not an Amazon Reviews
model.  No external interaction or review data is used.
"""
from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.config import DATA_DIR, N_ITEMS, N_USERS, OUTPUT_DIR
from src.data import load_item_meta, to_csr


QWEN_CACHE = OUTPUT_DIR / "zobbo0408_item_qwen3emb_4B.npy"
TEAM_QWEN_CACHE = OUTPUT_DIR / "kwonyeonghun_item_qwen3emb_4B.npy"
L3_SEMANTIC_CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v5" / "l3ae_qwen_semantic_f16.npy"
DIN_QWEN_CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v5" / "din_qwen_128.npy"
BEHAVIOR_CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v5" / "review_behavior.pkl"
FAMILY_CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v5" / "item_family.npy"
DAY = 86_400_000
GIFT = re.compile(
    r"\bgift\b|\bfor my (husband|wife|son|daughter|kids?|grand\w*|mom|mother|dad|father|"
    r"boyfriend|girlfriend|sister|brother|niece|nephew)\b|\bbought (this|these|it|them) for\b",
    re.I,
)
SIZE = re.compile(
    r"runs? (small|large|big|narrow|wide)|size (up|down)|too "
    r"(small|big|tight|large|loose|short|long)|order(ed)? a (size|half size)", re.I,
)


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{k} {v}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value)
    return str(value)


def _onehot(values: np.ndarray) -> sp.csr_matrix:
    values = np.asarray(values, np.int32)
    return sp.csr_matrix(
        (np.ones(len(values), np.float32), (np.arange(len(values)), values)),
        shape=(len(values), int(values.max()) + 1),
    )


def load_item_family() -> np.ndarray:
    """Sean V10-style title family, built only from supplied metadata."""
    if FAMILY_CACHE.exists():
        return np.load(FAMILY_CACHE)
    title = load_item_meta(["title"])["title"].fillna("").str.lower()
    title = title.str.replace(r"\b(size|sz)\b.*$", "", regex=True)
    title = title.str.replace(r"\b(black|white|red|blue|green|pink|purple|brown|gray|grey|navy)\b", "", regex=True)
    title = title.str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip().str.slice(0, 60)
    family = pd.factorize(title)[0].astype(np.int32)
    FAMILY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(FAMILY_CACHE, family)
    return family


def load_review_behavior() -> pd.DataFrame:
    """Cache gift/size/review-length flags without retaining review text."""
    if BEHAVIOR_CACHE.exists():
        return pd.read_pickle(BEHAVIOR_CACHE)
    rows = []
    with (DATA_DIR / "train_reviews.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            text = f"{value.get('title') or ''} {value.get('text') or ''}"
            rows.append((
                int(value["user_id"]), int(value["item_id"]),
                float(bool(GIFT.search(text))), float(bool(SIZE.search(text))),
                float(len(text)), float(bool(value.get("verified_purchase", False))),
                float(value.get("helpful_vote") or 0),
            ))
    frame = pd.DataFrame(rows, columns=[
        "user_id", "item_id", "gift", "size", "review_len", "verified", "helpful",
    ])
    BEHAVIOR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(frame, BEHAVIOR_CACHE)
    return frame


class ProfileCandidatePack:
    """Fold-safe positive/negative, short/long and conditional-popularity scorer."""

    SCORE_COLUMNS = (
        "s_pos_weighted", "s_neg_avoid", "s_recent3", "s_recent5", "s_recent10",
        "s_long_ease", "s_cond_pop", "s_profile",
    )

    def __init__(self, history: pd.DataFrame, ease_matrix: np.ndarray):
        u = history.user_id.to_numpy(np.int32); i = history.item_id.to_numpy(np.int32)
        r = history.rating.to_numpy(np.float32); t = history.timestamp.to_numpy(np.int64)
        behavior = load_review_behavior()
        if not {"verified", "helpful"}.issubset(behavior):
            # Invalidate the old pre-extension cache once, without retaining text.
            BEHAVIOR_CACHE.unlink(missing_ok=True); behavior = load_review_behavior()
        joined = history[["user_id", "item_id"]].merge(
            behavior[["user_id", "item_id", "verified", "helpful"]],
            on=["user_id", "item_id"], how="left",
        ).fillna(0)
        confidence = 1.0 + joined.verified.to_numpy(np.float32) + np.log1p(
            joined.helpful.to_numpy(np.float32)
        )
        shape = (N_USERS, N_ITEMS)
        positive = r >= 4; negative = r <= 2
        self.pos = sp.csr_matrix((confidence[positive], (u[positive], i[positive])), shape=shape)
        self.neg = sp.csr_matrix((confidence[negative], (u[negative], i[negative])), shape=shape)
        self.full = to_csr(history).astype(np.float32)
        self.ease = ease_matrix
        order = np.lexsort((-t, u))
        recent = {}
        for k in (3, 5, 10):
            rank = pd.Series(u[order]).groupby(u[order], sort=False).cumcount().to_numpy()
            chosen = order[rank < k]
            recent[k] = sp.csr_matrix(
                (np.ones(len(chosen), np.float32), (u[chosen], i[chosen])), shape=shape,
            )
        self.recent = recent
        meta = load_item_meta(["store", "categories", "price"])
        store = pd.factorize(meta.store.fillna(""))[0].astype(np.int32)
        leaf_text = meta.categories.apply(lambda x: str(x[-1]) if isinstance(x, list) and x else "")
        leaf = pd.factorize(leaf_text)[0].astype(np.int32)
        price = pd.to_numeric(meta.price, errors="coerce").fillna(-1).to_numpy(np.float32)
        valid = price >= 0
        edges = np.quantile(price[valid], [0, .2, .4, .6, .8, 1]) if valid.any() else np.arange(6)
        price_bin = np.digitize(price, np.unique(edges)[1:-1]).astype(np.int32)
        self.item_groups = (store, leaf, price_bin)
        self.user_group = []; self.group_item_pop = []
        counts = np.asarray(self.full.sum(0)).ravel().astype(np.float32)
        for values in self.item_groups:
            onehot = _onehot(values)
            totals = np.asarray(onehot.T @ counts).ravel().astype(np.float32)
            average = totals[values] / np.maximum(np.bincount(values)[values], 1)
            average /= max(float(average.max()), 1e-6)
            self.group_item_pop.append(average.astype(np.float32))
            self.user_group.append((self.full @ onehot).tocsr())
        self.length = np.asarray(self.full.sum(1)).ravel().astype(np.float32)
        del joined, behavior

    @staticmethod
    def _score(source, users, matrix):
        return np.asarray(source[users] @ matrix, np.float32)

    def score_batch(self, users: np.ndarray) -> dict[str, np.ndarray]:
        users = np.asarray(users, np.int32)
        pos = self._score(self.pos, users, self.ease)
        neg = self._score(self.neg, users, self.ease)
        long = self._score(self.full, users, self.ease)
        recent = {k: self._score(value, users, self.ease) for k, value in self.recent.items()}
        cond = np.zeros((len(users), N_ITEMS), np.float32)
        for user_group, values, item_pop in zip(self.user_group, self.item_groups, self.group_item_pop):
            preference = user_group[users].toarray().astype(np.float32)
            preference /= np.maximum(preference.sum(1, keepdims=True), 1)
            cond += preference[:, values] * item_pop[None, :]
        cond /= len(self.item_groups)
        def row_norm(x):
            scale = np.max(np.abs(x), axis=1, keepdims=True) + 1e-6
            return x / scale
        profile = (
            .28 * row_norm(pos) - .12 * row_norm(neg) + .18 * row_norm(recent[3]) +
            .14 * row_norm(recent[5]) + .10 * row_norm(recent[10]) +
            .13 * row_norm(long) + .05 * row_norm(cond)
        ).astype(np.float32)
        return {
            "s_pos_weighted": pos, "s_neg_avoid": -neg, "s_recent3": recent[3],
            "s_recent5": recent[5], "s_recent10": recent[10], "s_long_ease": long,
            "s_cond_pop": cond, "s_profile": profile,
        }


def item_texts() -> list[str]:
    """Build one document per item from the metadata supplied by Kaggle."""
    documents = [""] * N_ITEMS
    path = DATA_DIR / "item_meta.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            item = int(row["item_id"])
            fields = (
                row.get("title"), row.get("main_category"), row.get("categories"),
                row.get("store"), row.get("features"), row.get("description"),
                row.get("details"),
            )
            documents[item] = " | ".join(part for part in map(_text, fields) if part)[:12000]
    if any(not document for document in documents):
        missing = sum(not document for document in documents)
        print(f"[qwen] metadata text missing for {missing:,} items", flush=True)
    return documents


def load_qwen_embeddings(batch_size: int = 8) -> np.ndarray:
    """Reuse the team cache when present, otherwise encode provided metadata."""
    for path in (TEAM_QWEN_CACHE, QWEN_CACHE):
        if path.exists():
            values = np.load(path, mmap_mode="r")
            if values.shape[0] != N_ITEMS:
                raise ValueError(f"Qwen cache has {values.shape[0]} items, expected {N_ITEMS}: {path}")
            print(f"[qwen] loaded={path} shape={values.shape}", flush=True)
            return np.asarray(values, np.float32)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Qwen embeddings require sentence-transformers: "
            "python -m pip install sentence-transformers"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-Embedding-4B generation requires CUDA in this pipeline")
    model = SentenceTransformer(
        "Qwen/Qwen3-Embedding-4B", device="cuda",
        model_kwargs={"dtype": torch.bfloat16},
        tokenizer_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = 512
    documents = item_texts()
    order = np.argsort(np.fromiter((len(x) for x in documents), np.int32))
    encoded = model.encode(
        [documents[index] for index in order], batch_size=batch_size,
        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True,
    )
    result = np.empty_like(encoded, dtype=np.float32)
    result[order] = encoded
    QWEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(QWEN_CACHE, result)
    print(f"[qwen] saved={QWEN_CACHE} shape={result.shape}", flush=True)
    del model, encoded, documents
    gc.collect(); torch.cuda.empty_cache()
    return result


def _inverse_spd(matrix: torch.Tensor) -> torch.Tensor:
    factor = torch.linalg.cholesky(matrix)
    inverse = torch.cholesky_inverse(factor)
    del factor
    return inverse


def load_semantic_matrix(embeddings: np.ndarray, lam_f: float = 3.0) -> np.ndarray:
    """S = EASE(FF^T, lambda_f), cached as float16 on CPU/disk."""
    if L3_SEMANTIC_CACHE.exists():
        semantic = np.load(L3_SEMANTIC_CACHE, mmap_mode="r")
        if semantic.shape == (N_ITEMS, N_ITEMS):
            print(f"[l3ae] semantic cache={L3_SEMANTIC_CACHE}", flush=True)
            return semantic
    if not torch.cuda.is_available():
        raise RuntimeError("L3AE semantic matrix construction requires CUDA")
    device = torch.device("cuda")
    values = torch.as_tensor(np.asarray(embeddings, np.float32), device=device)
    values = values / values.norm(dim=1, keepdim=True).clamp_min(1e-9)
    gram = values @ values.T
    del values
    gram.diagonal().add_(lam_f)
    inverse = _inverse_spd(gram)
    del gram
    denominator = -inverse.diagonal().clone()
    inverse.div_(denominator[None, :])
    del denominator
    semantic = inverse
    semantic.fill_diagonal_(0)
    L3_SEMANTIC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(L3_SEMANTIC_CACHE, semantic.cpu().numpy().astype(np.float16))
    del semantic
    gc.collect(); torch.cuda.empty_cache()
    print(f"[l3ae] saved semantic={L3_SEMANTIC_CACHE}", flush=True)
    return np.load(L3_SEMANTIC_CACHE, mmap_mode="r")


def load_din_embeddings(embeddings: np.ndarray, dimensions: int = 128) -> np.ndarray:
    """Compact Qwen semantics for candidate-to-history attention features."""
    path = DIN_QWEN_CACHE.with_name(f"din_qwen_{dimensions}.npy")
    if path.exists():
        values = np.load(path, mmap_mode="r")
        if values.shape == (N_ITEMS, dimensions):
            print(f"[din] loaded={path} shape={values.shape}", flush=True)
            return np.asarray(values, np.float32)
    reducer = TruncatedSVD(n_components=dimensions, n_iter=5, random_state=42)
    values = reducer.fit_transform(np.asarray(embeddings, np.float32))
    values = normalize(values).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values.astype(np.float16))
    print(
        f"[din] saved={path} explained={float(reducer.explained_variance_ratio_.sum()):.4f}",
        flush=True,
    )
    return values


class L3AEBundle:
    """L3AE closed-form scorer using interactions plus Qwen item semantics."""

    def __init__(self, history: pd.DataFrame, semantic: np.ndarray, lam=500.0, gamma=300.0):
        if not torch.cuda.is_available():
            raise RuntimeError("L3AE scoring requires CUDA")
        self.device = torch.device("cuda")
        self.X = to_csr(history).astype(np.float32)
        gram = torch.from_numpy((self.X.T @ self.X).toarray()).to(self.device)
        system = gram.clone()
        system.diagonal().add_(lam + gamma)
        inverse = _inverse_spd(system)
        del system
        semantic_gpu = torch.from_numpy(np.asarray(semantic, np.float32)).to(self.device)
        gram.add_(semantic_gpu, alpha=gamma)
        del semantic_gpu
        mixed = inverse @ gram
        del gram
        ratio = mixed.diagonal().clone() / inverse.diagonal()
        inverse.mul_(ratio[None, :])
        mixed.sub_(inverse)
        self.B = mixed
        self.B.fill_diagonal_(0)
        del inverse, ratio
        gc.collect(); torch.cuda.empty_cache()

    @torch.inference_mode()
    def score(self, users: np.ndarray, matrix: sp.csr_matrix | None = None) -> np.ndarray:
        source = self.X if matrix is None else matrix
        users = np.asarray(users, np.int32)
        x = torch.from_numpy(source[users].toarray().astype(np.float32)).to(self.device)
        score = x @ self.B
        score[x > 0] = -torch.inf
        result = score.cpu().numpy()
        del x, score
        return result


def _top_mean(values: np.ndarray, k: int) -> np.ndarray:
    if values.shape[1] == 0:
        return np.zeros(values.shape[0], np.float32)
    k = min(k, values.shape[1])
    if k == 1:
        return values.max(1).astype(np.float32)
    chosen = np.partition(values, values.shape[1] - k, axis=1)[:, -k:]
    return chosen.mean(1).astype(np.float32)


class DINPreferencePack:
    """Candidate-conditioned history matching inspired by DIN.

    This is deliberately a feature pack rather than another large end-to-end
    model: the OOF stacker learns how much to trust semantic, collaborative,
    recent, positive and negative matches for each source/user segment.
    """

    def __init__(self, history: pd.DataFrame, qwen_embedding: np.ndarray,
                 simplex_bundle, metadata: dict):
        self.semantic = np.asarray(qwen_embedding, np.float32)
        simplex = simplex_bundle[0]
        collaborative = simplex.item_embedding.weight[:N_ITEMS].detach().float().cpu().numpy()
        self.collaborative = normalize(collaborative).astype(np.float32)
        self.store = np.asarray(metadata["store"])
        self.leaf = np.asarray(metadata["leaf"])
        self.cat2 = np.asarray(metadata["cat2"])
        self.history = {}
        ordered = history.sort_values(
            ["user_id", "timestamp"], ascending=[True, False], kind="stable",
        )
        for user, group in ordered.groupby("user_id", sort=False):
            items = group.item_id.to_numpy(np.int32)
            rating = group.rating.to_numpy(np.float32)
            self.history[int(user)] = (
                items, items[rating >= 4], items[rating <= 2],
            )

    @staticmethod
    def _similarities(candidate, item_embedding, history_items):
        if len(history_items) == 0:
            return np.empty((len(candidate), 0), np.float32)
        return item_embedding[candidate] @ item_embedding[history_items].T

    def add(self, frame: pd.DataFrame) -> pd.DataFrame:
        features = {
            name: np.zeros(len(frame), np.float32) for name in (
                "din_sem_top1", "din_sem_top3", "din_sem_top5", "din_sem_recent",
                "din_sem_recent3", "din_sem_recent5", "din_sem_recent10", "din_sem_short_long",
                "din_sem_pos1", "din_sem_pos3", "din_sem_neg1", "din_sem_neg3",
                "din_sem_margin", "din_cf_top1", "din_cf_top3", "din_cf_top5",
                "din_cf_recent", "din_cf_recent3", "din_cf_recent5", "din_cf_recent10",
                "din_cf_short_long", "din_store_match", "din_leaf_match", "din_cat2_match",
                "din_pos_missing", "din_neg_missing",
            )
        }
        users = frame.user_id.to_numpy(np.int32)
        items = frame.item_id.to_numpy(np.int32)
        order = np.argsort(users, kind="stable")
        unique, first, counts = np.unique(users[order], return_index=True, return_counts=True)
        for index, (user, start, count) in enumerate(zip(unique, first, counts)):
            rows = order[start:start + count]
            candidate = items[rows]
            all_items, positive, negative = self.history.get(int(user), (
                np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int32),
            ))
            semantic = self._similarities(candidate, self.semantic, all_items)
            collaborative = self._similarities(candidate, self.collaborative, all_items)
            for prefix, values in (("din_sem", semantic), ("din_cf", collaborative)):
                features[f"{prefix}_top1"][rows] = _top_mean(values, 1)
                features[f"{prefix}_top3"][rows] = _top_mean(values, 3)
                features[f"{prefix}_top5"][rows] = _top_mean(values, 5)
                if values.shape[1]:
                    weights = np.exp(-np.arange(values.shape[1], dtype=np.float32) / 8.0)
                    weights /= weights.sum()
                    features[f"{prefix}_recent"][rows] = values @ weights
                    for width in (3, 5, 10):
                        features[f"{prefix}_recent{width}"][rows] = _top_mean(
                            values[:, :min(width, values.shape[1])], min(width, values.shape[1]),
                        )
                    features[f"{prefix}_short_long"][rows] = (
                        features[f"{prefix}_recent3"][rows] - features[f"{prefix}_top5"][rows]
                    )
            pos = self._similarities(candidate, self.semantic, positive)
            neg = self._similarities(candidate, self.semantic, negative)
            features["din_sem_pos1"][rows] = _top_mean(pos, 1)
            features["din_sem_pos3"][rows] = _top_mean(pos, 3)
            features["din_sem_neg1"][rows] = _top_mean(neg, 1)
            features["din_sem_neg3"][rows] = _top_mean(neg, 3)
            features["din_sem_margin"][rows] = (
                features["din_sem_pos3"][rows] - features["din_sem_neg3"][rows]
            )
            features["din_pos_missing"][rows] = float(len(positive) == 0)
            features["din_neg_missing"][rows] = float(len(negative) == 0)
            if len(all_items):
                features["din_store_match"][rows] = (
                    self.store[candidate, None] == self.store[all_items][None, :]
                ).mean(1)
                features["din_leaf_match"][rows] = (
                    self.leaf[candidate, None] == self.leaf[all_items][None, :]
                ).mean(1)
                features["din_cat2_match"][rows] = (
                    self.cat2[candidate, None] == self.cat2[all_items][None, :]
                ).mean(1)
            if index and index % 1000 == 0:
                print(f"[din] users={index:,}/{len(unique):,}", flush=True)
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(features)], axis=1)


class SeanV10FeaturePack:
    """Validated Sean V10 signals, computed from the visible fold history.

    The large EASE matrix is borrowed from the already-created candidate
    builder.  Only a small user block is multiplied at add() time, so this
    class does not allocate another item-item matrix.
    """

    COLUMNS = (
        "lc_overlap", "lc_gap", "lc_inside", "u_gift", "u_size", "u_review_len",
        "u_verified_ratio", "u_helpful_mean",
        "sib_cnt", "dept_share", "s_ease_pos", "s_ease_neg",
        "s_ease_margin", "ease_pos_missing", "ease_neg_missing",
    )

    def __init__(self, history: pd.DataFrame, metadata: dict, ease_matrix: np.ndarray):
        u = history.user_id.to_numpy(np.int32)
        i = history.item_id.to_numpy(np.int32)
        r = history.rating.to_numpy(np.float32)
        t = history.timestamp.to_numpy(np.int64)
        self.X = to_csr(history).astype(np.float32)
        self.Xpos = sp.csr_matrix(((r >= 4).astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
        self.Xneg = sp.csr_matrix(((r <= 2).astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
        self.pos_missing = (np.asarray(self.Xpos.sum(1)).ravel() == 0).astype(np.float32)
        self.neg_missing = (np.asarray(self.Xneg.sum(1)).ravel() == 0).astype(np.float32)
        # Keep the builder-owned matrix by reference.  Casting here could make
        # a second 19,547 x 19,547 allocation.
        self.ease = ease_matrix
        self.length = np.asarray(self.X.sum(1)).ravel().astype(np.float32)

        self.u_first = pd.Series(t).groupby(u).min().reindex(np.arange(N_USERS)).to_numpy(np.float64)
        self.u_last = pd.Series(t).groupby(u).max().reindex(np.arange(N_USERS)).to_numpy(np.float64)
        self.i_first = pd.Series(t).groupby(i).min().reindex(np.arange(N_ITEMS)).to_numpy(np.float64)
        self.i_last = pd.Series(t).groupby(i).max().reindex(np.arange(N_ITEMS)).to_numpy(np.float64)
        order = np.lexsort((t, i))
        self.key_sorted = i[order].astype(np.int64) * 10**13 + t[order]
        self.i_pop = np.bincount(i, minlength=N_ITEMS).astype(np.float32)

        behavior = load_review_behavior().merge(
            history[["user_id", "item_id"]], on=["user_id", "item_id"], how="inner",
        )
        stats = behavior.groupby("user_id")[[
            "gift", "size", "review_len", "verified", "helpful",
        ]].mean()
        self.user_behavior = stats.reindex(np.arange(N_USERS)).fillna(0).to_numpy(np.float32)
        del behavior, stats

        family = load_item_family()
        dept = np.asarray(metadata["dept"], np.int32)
        self.family = family; self.dept = dept
        self.U_family = (self.X @ _onehot(family)).tocsr()
        self.U_dept = (self.X @ _onehot(dept)).tocsr()

    @staticmethod
    def _pair(matrix: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return np.asarray(matrix[rows, cols]).ravel().astype(np.float32)

    def _conditional_ease(self, users: np.ndarray, items: np.ndarray, source: sp.csr_matrix) -> np.ndarray:
        result = np.empty(len(users), np.float32)
        order = np.argsort(users, kind="stable")
        unique, first, counts = np.unique(users[order], return_index=True, return_counts=True)
        for start in range(0, len(unique), 128):
            end = min(start + 128, len(unique))
            block_users = unique[start:end]
            left = first[start]; right = first[end - 1] + counts[end - 1]
            rows = order[left:right]
            local = np.searchsorted(block_users, users[rows])
            scores = np.asarray(source[block_users] @ self.ease, np.float32)
            result[rows] = scores[local, items[rows]]
            del scores
        return result

    def add(self, frame: pd.DataFrame) -> pd.DataFrame:
        u = frame.user_id.to_numpy(np.int32)
        i = frame.item_id.to_numpy(np.int32)
        uf, ul, itf, itl = self.u_first[u], self.u_last[u], self.i_first[i], self.i_last[i]
        span = np.maximum(ul - uf, DAY)
        overlap = np.clip(np.minimum(ul, itl) - np.maximum(uf, itf), 0, None)
        gap = np.where(itl < uf, (itl - uf) / DAY, np.where(itf > ul, (itf - ul) / DAY, 0.0))
        lo = np.searchsorted(
            self.key_sorted, i.astype(np.int64) * 10**13 + np.nan_to_num(uf, nan=0).astype(np.int64),
            side="left",
        )
        hi = np.searchsorted(
            self.key_sorted, i.astype(np.int64) * 10**13 + np.nan_to_num(ul, nan=0).astype(np.int64),
            side="right",
        )
        positive = self._conditional_ease(u, i, self.Xpos)
        negative = self._conditional_ease(u, i, self.Xneg)
        behavior = self.user_behavior[u]
        values = {
            "lc_overlap": (overlap / span).astype(np.float32),
            "lc_gap": gap.astype(np.float32),
            "lc_inside": ((hi - lo) / np.maximum(self.i_pop[i], 1)).astype(np.float32),
            "u_gift": behavior[:, 0], "u_size": behavior[:, 1], "u_review_len": behavior[:, 2],
            "u_verified_ratio": behavior[:, 3], "u_helpful_mean": behavior[:, 4],
            "sib_cnt": (self._pair(self.U_family, u, self.family[i]) - self._pair(self.X, u, i)).astype(np.float32),
            "dept_share": (self._pair(self.U_dept, u, self.dept[i]) / np.maximum(self.length[u], 1)).astype(np.float32),
            "s_ease_pos": positive, "s_ease_neg": negative,
            "s_ease_margin": (positive - negative).astype(np.float32),
            "ease_pos_missing": self.pos_missing[u],
            "ease_neg_missing": self.neg_missing[u],
        }
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(values)], axis=1)


def configure_sources(FT, recvae_k: int, ordering_k: int, l3_k: int) -> None:
    """Keep V4 bit positions stable and change only actual candidate depths."""
    updated = []
    for name, score, topk, flag in FT.SOURCES:
        if name == "recvae_50":
            # V4's feature builder emits this legacy source indicator.  Keep
            # the bit for checkpoint compatibility; it does not add candidates
            # beyond the configurable outer RecVAE K.
            topk = min(recvae_k, 50)
        elif name == "recvae_100":
            topk = recvae_k
        elif name == "ordering_v4_100":
            topk = ordering_k
        updated.append((name, score, topk, flag))
    if not any(name == "l3q_100" for name, *_ in updated):
        updated.append(("l3q_100", "s_l3q", l3_k, False))
    if not any(name == "profile_100" for name, *_ in updated):
        updated.append(("profile_100", "s_profile", 100, False))
    FT.SOURCES[:] = updated
    FT.BIT.clear(); FT.BIT.update({name: 1 << j for j, (name, *_) in enumerate(updated)})
    if len(updated) > 31:
        raise ValueError("Candidate source bitmask exceeds uint32 capacity")


class V5BuilderMixin:
    def configure_v5(self, freedom_state, simplex_bundle, recvae_bundle, ordering_pack,
                     l3_bundle, profile_pack):
        super().configure_v4(freedom_state, simplex_bundle, recvae_bundle, ordering_pack)
        self.l3_bundle = l3_bundle
        self.profile_pack = profile_pack
        return self

    def _scores(self, users, interaction_batch):
        scores = super()._scores(users, interaction_batch)
        scores["s_l3q"] = self.l3_bundle.score(np.asarray(users, np.int32), self.X)
        scores.update(self.profile_pack.score_batch(np.asarray(users, np.int32)))
        return scores

    def build(self, users, batch=192):
        frame = super().build(users, batch=batch)
        grouped = frame.groupby("user_id", sort=False)
        size = grouped.item_id.transform("size").to_numpy(np.float32)
        frame["r_l3q"] = grouped["s_l3q"].rank(ascending=False, method="first").to_numpy(np.float32)
        maximum = grouped["s_l3q"].transform("max").abs().to_numpy(np.float32)
        frame["z_l3q"] = frame.s_l3q.to_numpy(np.float32) / (maximum + 1e-9)
        frame["pct_l3q"] = frame.r_l3q.to_numpy(np.float32) / np.maximum(size, 1)
        bit = np.uint32(self.BIT_REF["l3q_100"])
        frame["src_l3q"] = ((frame.src.to_numpy(np.uint32) & bit) != 0).astype(np.float32)
        for score in ProfileCandidatePack.SCORE_COLUMNS:
            name = score.removeprefix("s_")
            frame[f"r_{name}"] = grouped[score].rank(ascending=False, method="first").to_numpy(np.float32)
            maximum = grouped[score].transform("max").abs().to_numpy(np.float32)
            frame[f"z_{name}"] = frame[score].to_numpy(np.float32) / (maximum + 1e-9)
            frame[f"pct_{name}"] = frame[f"r_{name}"].to_numpy(np.float32) / np.maximum(size, 1)
        bit = np.uint32(self.BIT_REF["profile_100"])
        frame["src_profile"] = ((frame.src.to_numpy(np.uint32) & bit) != 0).astype(np.float32)
        # Dynamic source budget: content/profile candidates get more room for
        # short or narrow-history users and less for long, stable histories.
        history = self.profile_pack.length[frame.user_id.to_numpy(np.int32)]
        quota = np.where(history <= 10, 100, np.where(history >= 25, 65, 80)).astype(np.float32)
        profile_only = frame.src.to_numpy(np.uint32) == bit
        keep = (~profile_only) | (frame.r_profile.to_numpy(np.float32) <= quota)
        frame = frame.loc[keep].reset_index(drop=True)
        frame["profile_quota"] = quota[keep]
        return frame


def make_v5_builder(FT, V4Builder):
    class V5Builder(V5BuilderMixin, V4Builder):
        BIT_REF = FT.BIT

    return V5Builder
