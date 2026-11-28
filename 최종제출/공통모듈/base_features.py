"""2단계 랭커용 후보 생성 + feature 계산 — 담당: gnoesj (최재성)

후보 생성 (1단계):  RP3beta top-N ∪ EASE top-N  (이미 본 아이템 제외)
feature (2단계 재정렬용):
  - CF 점수: RP3beta, RP3beta(최근 가중), EASE, ItemKNN(cosine), 같은 날 co-occurrence(장바구니, L2)
  - 콘텐츠(L12): 상품명+카테고리+브랜드 TF-IDF → LSA(256차원) 유저 프로필과의 cosine
  - 메타 일치: 같은 store / leaf 카테고리 / 2단계 카테고리 / Department 이력 수 (EDA lift 3.2 / 2.4 / 1.2 / 1.1)
  - 아이템: 인기도, 평균 평점, 메타 rating_number, 가격, 출시일
  - 시간: 아이템 리뷰 시기 vs 유저 활동 시기
  - 유저: 이력 수, 활동 기간, 같은 날 리뷰 비율, 평균 가격
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ease_base import fit_ease  # noqa: E402
from rp3beta import RP3b  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_item_meta, to_csr  # noqa: E402

DAY = 86_400_000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ───────────────────────── 아이템 메타 (분할과 무관, 한 번만) ─────────────────────────
def _dept(d):
    d = ((d or {}).get("Department") or "").lower().replace("'", "")
    for k, v in [("unisex", "unisex"), ("women", "women"), ("ladies", "women"), ("men", "men"), ("girl", "girls"),
                 ("boy", "boys"), ("baby", "baby"), ("kid", "kids")]:
        if k in d:
            return v
    return d or None


def load_meta_arrays(dim: int = 256):
    cache = OUTPUT_DIR / "gnoesj_meta_arrays.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    meta = load_item_meta(["title", "categories", "store", "price", "details", "average_rating", "rating_number"])
    cats = meta["categories"].map(lambda c: c if isinstance(c, list) else [])
    out = {
        "store": pd.factorize(meta["store"].fillna("__na__"))[0],
        "leaf": pd.factorize(cats.map(lambda c: ">".join(c[1:])))[0],
        "cat2": pd.factorize(cats.map(lambda c: ">".join(c[1:3])))[0],
        "dept": pd.factorize(meta["details"].map(_dept).fillna("__na__"))[0],
        "price": meta["price"].astype(float).to_numpy(),
        "avg_rating": meta["average_rating"].astype(float).to_numpy(),
        "rating_number": np.log1p(meta["rating_number"].fillna(0).astype(float).to_numpy()),
        "first_avail": pd.to_datetime(meta["details"].map(lambda d: (d or {}).get("Date First Available")),
                                      format="%B %d, %Y", errors="coerce").astype("int64").to_numpy() / 1e6,
    }
    out["first_avail"][out["first_avail"] < 0] = np.nan  # NaT
    text = (meta["title"].fillna("") + " " + cats.map(lambda c: " ".join(c[1:])) + " " + meta["store"].fillna(""))
    tfidf = TfidfVectorizer(min_df=2, max_features=60000, ngram_range=(1, 2), sublinear_tf=True,
                            stop_words="english").fit_transform(text)
    E = TruncatedSVD(dim, random_state=42).fit_transform(tfidf)
    out["lsa"] = normalize(E).astype(np.float32)
    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.to_pickle(out, cache)
    return out


def load_st_embeddings(model_name: str = "BAAI/bge-small-en-v1.5"):
    """공개 사전학습 문장 임베딩 모델로 아이템 텍스트(상품명·카테고리·브랜드·특징) 임베딩. (규칙상 허용)"""
    cache = OUTPUT_DIR / f"gnoesj_item_st_{model_name.split('/')[-1]}.npy"
    if cache.exists():
        return np.load(cache)
    from sentence_transformers import SentenceTransformer

    meta = load_item_meta(["title", "categories", "store", "features"])
    cats = meta["categories"].map(lambda c: " > ".join(c[1:]) if isinstance(c, list) else "")
    feats = meta["features"].map(lambda f: "; ".join(f[:5]) if isinstance(f, list) else "")
    text = (meta["title"].fillna("") + " | " + cats + " | " + meta["store"].fillna("") + " | " + feats).tolist()
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = 256
    E = model.encode(text, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(cache, E)
    return E


def load_block_rank() -> np.ndarray:
    """[Ordering Artifact] train_reviews.jsonl은 유저 단위 블록으로 저장돼 있고, 블록 순서가 가까운 유저끼리
    같은 아이템을 산 경우가 많다(교수님 추가공지, 이번 대회에 한해 활용 허용). 반환: rank[user_id] = 블록 순서."""
    cache = OUTPUT_DIR / "gnoesj_block_rank.npy"
    if cache.exists():
        return np.load(cache)
    import json

    from src.config import DATA_DIR

    order, seen = [], set()
    with open(DATA_DIR / "train_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)["user_id"]
            if u not in seen:
                seen.add(u)
                order.append(u)
    rank = np.empty(N_USERS, np.int64)
    rank[np.array(order)] = np.arange(len(order))
    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(cache, rank)
    return rank


ORD_WINDOWS = (1, 3, 10, 30)


def _neighbor_matrix(rank, w, weighted=False):
    """(users x users) 블록 순서 ±w 이웃 행렬. weighted면 1/거리."""
    order = np.argsort(rank)
    rows, cols, vals = [], [], []
    for off in range(-w, w + 1):
        if off == 0:
            continue
        k = np.arange(N_USERS)
        ok = (k + off >= 0) & (k + off < N_USERS)
        rows.append(order[k[ok]])
        cols.append(order[k[ok] + off])
        vals.append(np.full(ok.sum(), 1.0 / abs(off) if weighted else 1.0, np.float32))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N_USERS, N_USERS))


def _onehot(codes, n_rows=N_ITEMS):
    codes = np.asarray(codes)
    return sp.csr_matrix((np.ones(len(codes), np.float32), (np.arange(n_rows), codes)),
                         shape=(n_rows, codes.max() + 1))


def _cosine_cooc(Xr):
    """Xr: (rows x items) 0/1. 아이템 cosine 유사도 (대각 0)."""
    C = (Xr.T @ Xr).tocsr().astype(np.float32)
    C.setdiag(0)
    C.eliminate_zeros()
    d = np.sqrt(np.asarray(Xr.sum(axis=0)).ravel()) + 1e-6
    return (sp.diags(1 / d) @ C @ sp.diags(1 / d)).astype(np.float32).tocsr()


# ───────────────────────── 분할별 모델 (tr 또는 전체 train) ─────────────────────────
def _last_k(df, k, decay=None):
    """유저별 최근 k개 아이템 (decay가 있으면 최신 1, 그다음 decay, decay², …). df는 (user, timestamp) 정렬."""
    pos = df.groupby("user_id").cumcount(ascending=False).to_numpy()
    d = df[pos < k]
    w = np.ones(len(d), np.float32) if decay is None else (decay ** pos[pos < k]).astype(np.float32)
    return sp.csr_matrix((w, (d["user_id"], d["item_id"])), shape=(N_USERS, N_ITEMS))


def _transitions(df):
    """시간순 이력에서 'A 바로 다음 B' 빈도 (행 정규화). df는 (user, timestamp) 정렬."""
    u, it = df["user_id"].to_numpy(), df["item_id"].to_numpy()
    same = u[1:] == u[:-1]
    T = sp.csr_matrix((np.ones(same.sum(), np.float32), (it[:-1][same], it[1:][same])), shape=(N_ITEMS, N_ITEMS))
    T.setdiag(0)
    T.eliminate_zeros()
    return (sp.diags(1 / (np.asarray(T.sum(1)).ravel() + 1)) @ T).tocsr()


class FeatureBuilder:
    def __init__(self, df: pd.DataFrame, M: dict, lam=200, alpha=0.4, beta=0.3, use_order=True, extra=False):
        """extra=True (v5): iALS, EASE λ1000, P3, 아이템 전이, 최근 5개 메타 일치 feature 추가 (15단계)."""
        t = time.time()
        self.M = M
        self.use_order = use_order
        self.extra = extra
        df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
        self.X = X = to_csr(df)
        u, i, ts = df["user_id"].to_numpy(), df["item_id"].to_numpy(), df["timestamp"].to_numpy()

        # CF 모델
        self.W_rp3 = RP3b(X).weights(alpha, beta)
        self.W_knn = _cosine_cooc(X)
        sess = pd.factorize(pd.Series(u).astype(str) + "_" + pd.Series(ts // DAY).astype(str))[0]
        Xs = sp.csr_matrix((np.ones(len(df), np.float32), (sess, i)), shape=(sess.max() + 1, N_ITEMS))
        Xs.data[:] = 1
        self.W_sd = _cosine_cooc(Xs)
        log(f"  RP3b/KNN/same-day 완료 ({time.time() - t:.0f}s), EASE 학습 중…")
        self.B = fit_ease(X, lam)
        log(f"  EASE 완료 ({time.time() - t:.0f}s), BPR-MF 학습 중…")
        # BPR-MF (L16): 단독 0.0374 (dim128, reg 0.01, 30 epoch). co-occurrence 계열과 성격이 달라 feature로 추가
        from mf_models import fit_bpr
        self.P, self.Q, self.bq = fit_bpr(X, dim=128, epochs=30, lr=5e-3, reg=1e-2)
        log(f"  BPR-MF 완료 ({time.time() - t:.0f}s)")

        if extra:
            from mf_models import fit_ials
            # iALS (implicit MF): 단독 0.0354 (dim64 α20 λ10). BPR과 다른 손실(가중 최소제곱)
            self.P_ials, self.Q_ials = fit_ials(X, dim=64, alpha=20.0, reg=10.0, iters=12)
            self.B1k = fit_ease(X, 1000)  # 강한 정규화 → 인기 아이템 쪽
            self.W_p3 = RP3b(X).weights(1.0, 0.0)  # P3 (인기도 보정 없음)
            self.T = _transitions(df)
            self.Ts = (self.T + self.T.T).tocsr()
            self.L3 = _last_k(df, 3, decay=0.5)
            L5 = _last_k(df, 5)
            self.U_attr_l5 = {k: (L5 @ _onehot(M[k])).tocsr() for k in ["store", "leaf", "cat2"]}
            log(f"  extra(iALS·EASE1k·P3·전이·최근 메타) 완료 ({time.time() - t:.0f}s)")

        # [Ordering Artifact] 블록 순서 이웃 유저들의 (이 분할의 train) 아이템 카운트
        if use_order:
            rank = load_block_rank()
            self.S_ord = {f"ord_cnt{w}": (_neighbor_matrix(rank, w) @ X).tocsr() for w in ORD_WINDOWS}
            self.S_ord["ord_w30"] = (_neighbor_matrix(rank, 30, weighted=True) @ X).tocsr()
            log(f"  Ordering 이웃 행렬 완료 ({time.time() - t:.0f}s)")

        # 최근 가중 유저 벡터 (마지막 리뷰 기준 반감기 1년)
        last = df.groupby("user_id")["timestamp"].transform("max").to_numpy()
        w = 0.5 ** ((last - ts) / (365 * DAY))
        self.Xrec = sp.csr_matrix((w.astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))

        # 메타 일치용 (유저 x 속성) 카운트
        self.U_attr = {k: (X @ _onehot(M[k])).tocsr() for k in ["store", "leaf", "cat2", "dept"]}
        # 유저 콘텐츠 프로필 (L12: 본 아이템 프로필의 평균 → 정규화)
        self.emb = {k: M[k] for k in ("lsa", "st", "clip") if k in M}
        self.U_emb = {}
        for k, E in self.emb.items():
            U = np.asarray(X @ E)
            self.U_emb[k] = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)

        # 아이템 통계
        self.pop = np.asarray(X.sum(axis=0)).ravel()
        g = df.groupby("item_id")
        self.i_med_ts = g["timestamp"].median().reindex(range(N_ITEMS)).to_numpy()
        self.i_first_ts = g["timestamp"].min().reindex(range(N_ITEMS)).to_numpy()
        self.i_mean_rating = g["rating"].mean().reindex(range(N_ITEMS)).to_numpy()
        order = np.lexsort((ts, i))
        self.key = i[order].astype(np.int64) * 10 ** 13 + ts[order]  # (item, ts) 정렬 키 → 기간 내 카운트

        # 유저 통계
        gu = df.groupby("user_id")
        self.u_n = gu.size().reindex(range(N_USERS)).to_numpy()
        self.u_first = gu["timestamp"].min().reindex(range(N_USERS)).to_numpy()
        self.u_last = gu["timestamp"].max().reindex(range(N_USERS)).to_numpy()
        self.u_med = gu["timestamp"].median().reindex(range(N_USERS)).to_numpy()
        gap = gu["timestamp"].diff()
        self.u_sameday = (gap < DAY).groupby(df["user_id"]).mean().reindex(range(N_USERS)).to_numpy()
        price = M["price"][i]
        self.u_price = pd.Series(price).groupby(u).mean().reindex(range(N_USERS)).to_numpy()
        self.u_rating = gu["rating"].mean().reindex(range(N_USERS)).to_numpy()
        log(f"  FeatureBuilder 준비 완료 ({time.time() - t:.0f}s)")

    def _window_count(self, items, lo, hi):
        a = np.searchsorted(self.key, items.astype(np.int64) * 10 ** 13 + lo.astype(np.int64))
        b = np.searchsorted(self.key, items.astype(np.int64) * 10 ** 13 + hi.astype(np.int64))
        return (b - a).astype(np.float32)

    def build(self, users, n_cand=150, n_ord=30, batch=1024, cand_extra=None) -> pd.DataFrame:
        """cand_extra: {"s_bpr": 50, "s_lsa": 50, ...} → 그 점수 상위 N개도 후보에 추가 (v5, 16단계 B1)."""
        users = np.asarray(users)
        cand_extra = cand_extra or {}
        parts = []
        M = self.M
        for s in range(0, len(users), batch):
            ub = users[s:s + batch]
            Xb = self.X[ub]
            seen_r, seen_c = np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices
            S = {
                "s_rp3": (Xb @ self.W_rp3).toarray(),
                "s_ease": Xb @ self.B,
            }
            S["s_bpr"] = self.P[ub] @ self.Q.T + self.bq
            for k, E in self.emb.items():
                S[f"s_{k}"] = self.U_emb[k][ub] @ E.T
            cand = np.zeros((len(ub), N_ITEMS), bool)
            for k, n in [("s_rp3", n_cand), ("s_ease", n_cand)] + list(cand_extra.items()):
                A = S[k].copy()
                A[seen_r, seen_c] = -np.inf
                top = np.argpartition(-A, n, axis=1)[:, :n]
                np.put_along_axis(cand, top, True, axis=1)
            if self.use_order:
                # Ordering Artifact 후보: 블록 이웃(거리 역가중) 아이템 상위 n_ord개 (점수 > 0인 것만)
                for k, Sk in self.S_ord.items():
                    S[k] = Sk[ub].toarray()
                A = S["ord_w30"].copy()
                A[seen_r, seen_c] = 0
                top = np.argpartition(-A, n_ord, axis=1)[:, :n_ord]
                mask = np.zeros_like(cand)
                np.put_along_axis(mask, top, True, axis=1)
                cand |= mask & (A > 0)
            cand[seen_r, seen_c] = False
            r, c = np.nonzero(cand)
            S["s_rp3_rec"] = (self.Xrec[ub] @ self.W_rp3).toarray()
            S["s_knn"] = (Xb @ self.W_knn).toarray()
            S["s_sd"] = (Xb @ self.W_sd).toarray()
            if self.extra:
                S["s_ials"] = self.P_ials[ub] @ self.Q_ials.T
                S["s_ease1k"] = Xb @ self.B1k
                S["s_p3"] = (Xb @ self.W_p3).toarray()
                S["s_trn"] = (self.L3[ub] @ self.T).toarray()
                S["s_trs"] = (Xb @ self.Ts).toarray()
            f = {"user_id": ub[r].astype(np.int32), "item_id": c.astype(np.int32)}
            for k, A in S.items():
                f[k] = A[r, c].astype(np.float32)
            # max-sim: 유저 이력 중 가장 비슷한 아이템과의 cosine (평균 프로필이 놓치는 '여러 취향'을 보완, L12 C3)
            st, en = np.searchsorted(r, np.arange(len(ub))), np.searchsorted(r, np.arange(len(ub)), "right")
            for k, E in self.emb.items():
                mx = np.empty(len(r), np.float32)
                for j in range(len(ub)):
                    h = Xb.indices[Xb.indptr[j]:Xb.indptr[j + 1]]
                    mx[st[j]:en[j]] = (E[c[st[j]:en[j]]] @ E[h].T).max(axis=1)
                f[f"mx_{k}"] = mx
            for k, U in self.U_attr.items():
                f[f"n_{k}"] = U[ub].toarray()[r, M[k][c]].astype(np.float32)
            if self.extra:
                for k, U in self.U_attr_l5.items():
                    f[f"n_{k}_l5"] = U[ub].toarray()[r, M[k][c]].astype(np.float32)
            parts.append(pd.DataFrame(f))
        F = pd.concat(parts, ignore_index=True)

        # 아이템·유저·시간 feature (벡터 연산)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        un = self.u_n[u].astype(np.float32)
        for k in ["n_store", "n_leaf", "n_cat2", "n_dept"]:
            F[k.replace("n_", "f_")] = F[k] / un
        F["i_pop"] = np.log1p(self.pop[i]).astype(np.float32)
        F["i_mean_rating"] = self.i_mean_rating[i].astype(np.float32)
        F["i_avg_rating"] = M["avg_rating"][i].astype(np.float32)
        F["i_rating_number"] = M["rating_number"][i].astype(np.float32)
        F["i_price"] = M["price"][i].astype(np.float32)
        F["price_ratio"] = (M["price"][i] / self.u_price[u]).astype(np.float32)
        F["u_n"] = un
        F["u_span"] = ((self.u_last[u] - self.u_first[u]) / DAY).astype(np.float32)
        F["u_sameday"] = self.u_sameday[u].astype(np.float32)
        F["u_rating"] = self.u_rating[u].astype(np.float32)
        F["dt_med"] = ((self.i_med_ts[i] - self.u_med[u]) / DAY).astype(np.float32)
        F["dt_last"] = ((self.i_med_ts[i] - self.u_last[u]) / DAY).astype(np.float32)
        F["dt_first_review"] = ((self.i_first_ts[i] - self.u_last[u]) / DAY).astype(np.float32)
        F["dt_avail"] = ((M["first_avail"][i] - self.u_last[u]) / DAY).astype(np.float32)
        F["i_cnt_active"] = self._window_count(i, self.u_first[u] - 90 * DAY, self.u_last[u] + 90 * DAY)
        F["i_frac_active"] = F["i_cnt_active"] / np.maximum(self.pop[i], 1)
        F["i_cnt_last90"] = self._window_count(i, self.u_last[u] - 90 * DAY, self.u_last[u] + 90 * DAY)

        # 유저 내 순위 (모델 점수별)
        g = F.groupby("user_id", sort=False)
        extra = ["s_ials", "s_ease1k", "s_p3", "s_trn", "s_trs"] if self.extra else []
        for k in ["s_rp3", "s_ease", "s_rp3_rec", "s_knn", "s_sd", "s_bpr"] + extra + [f"s_{e}" for e in self.emb] + \
                 [f"mx_{e}" for e in self.emb]:
            name = k if k.startswith("mx_") else k[2:]  # s_rp3 → rp3, mx_st → mx_st
            F[f"r_{name}"] = g[k].rank(ascending=False, method="first").astype(np.float32)
            F[f"z_{name}"] = (F[k] / (g[k].transform("max").abs() + 1e-9)).astype(np.float32)
        return F
