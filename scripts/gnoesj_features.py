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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gnoesj_ease import fit_ease  # noqa: E402
from gnoesj_rp3b import RP3b  # noqa: E402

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
class FeatureBuilder:
    def __init__(self, df: pd.DataFrame, M: dict, lam=200, alpha=0.4, beta=0.3):
        t = time.time()
        self.M = M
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
        from gnoesj_mf import fit_bpr
        self.P, self.Q, self.bq = fit_bpr(X, dim=128, epochs=30, lr=5e-3, reg=1e-2)
        log(f"  BPR-MF 완료 ({time.time() - t:.0f}s)")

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

    def build(self, users, n_cand=150, batch=1024) -> pd.DataFrame:
        users = np.asarray(users)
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
            cand = np.zeros((len(ub), N_ITEMS), bool)
            for k in ("s_rp3", "s_ease"):
                A = S[k].copy()
                A[seen_r, seen_c] = -np.inf
                top = np.argpartition(-A, n_cand, axis=1)[:, :n_cand]
                np.put_along_axis(cand, top, True, axis=1)
            cand[seen_r, seen_c] = False
            r, c = np.nonzero(cand)
            S["s_rp3_rec"] = (self.Xrec[ub] @ self.W_rp3).toarray()
            S["s_knn"] = (Xb @ self.W_knn).toarray()
            S["s_bpr"] = self.P[ub] @ self.Q.T + self.bq
            S["s_sd"] = (Xb @ self.W_sd).toarray()
            for k, E in self.emb.items():
                S[f"s_{k}"] = self.U_emb[k][ub] @ E.T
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
        for k in ["s_rp3", "s_ease", "s_rp3_rec", "s_knn", "s_sd", "s_bpr"] + [f"s_{e}" for e in self.emb] + \
                 [f"mx_{e}" for e in self.emb]:
            name = k if k.startswith("mx_") else k[2:]  # s_rp3 → rp3, mx_st → mx_st
            F[f"r_{name}"] = g[k].rank(ascending=False, method="first").astype(np.float32)
            F[f"z_{name}"] = (F[k] / (g[k].transform("max").abs() + 1e-9)).astype(np.float32)
        return F
