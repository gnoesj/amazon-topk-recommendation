"""2단계 랭커 V5용 후보·feature (V3 + 상품 이미지: FashionCLIP·CLIP) — 담당: kwonyeonghun (권영훈)

V1(features.py)에서 바뀐 점
  + 리뷰 날짜 근접 feature d_w1/d_w7/d_w30: 아이템 리뷰 중 '유저가 리뷰를 쓴 날 ±w일'에 쓰인 비율
      (EDA: 정답 쌍에서 1.2~1.4배. 랭커 실험: +0.0012, 95% CI [+0.0003, +0.0022])
  + 상품명·소재 속성 일치 feature a_tag/a_mat: 유저 이력의 속성 비율 · 아이템 속성 (드문 속성일수록 큰 가중)
      (EDA: 종합 2.4배, 브랜드·카테고리가 달라도 2.1배. 랭커 실험: +0.0006, 경계선)
  (후보 출처와 UserKNN은 V1 그대로. 출처 3개와 UserKNN을 빼 봤더니 새 feature의 이득이 사라져 되돌림: 0.0771 → 0.0762)
  + fold를 (outer, inner) 두 단계로 지정 → 리더보드와 같은 '학습 90% / 적용 100%' 상황을 로컬에서 재현

    python scripts/V5_FashionCLIP_ImageSimilarity/features.py --outer 42                 # tr(90%)로 feature, va로 라벨 (검증 fold)
    python scripts/V5_FashionCLIP_ImageSimilarity/features.py --outer 42 --inner 1       # tr의 90%(=81%)로 feature, tr에서 떼어낸 10%로 라벨
    python scripts/V5_FashionCLIP_ImageSimilarity/features.py --outer 1 --only-pos       # 추가 학습 fold
    python scripts/V5_FashionCLIP_ImageSimilarity/features.py --test                     # 전체 train → test 유저
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))  # 최재성(gnoesj) 기반 코드 사본
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 이 폴더 (ease.py, features.py)

import gnoesj_features as gf  # noqa: E402
import gnoesj_mf  # noqa: E402
import gpu  # noqa: E402
import images  # noqa: E402
from gnoesj_features import DAY, FeatureBuilder, load_meta_arrays, log  # noqa: E402
from ease import fit_ease as fit_ease_fast  # noqa: E402

from src.config import DATA_DIR, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

# FeatureBuilder(gnoesj)가 부르는 무거운 계산을 GPU 구현으로 교체 (GPU가 없으면 각자 CPU 구현으로 자동 전환)
gf.fit_ease = fit_ease_fast        # EASE 역행렬
gnoesj_mf.fit_bpr = gpu.fit_bpr    # BPR-MF 학습
gnoesj_mf.fit_ials = gpu.fit_ials  # iALS

# (이름, 점수 열, 상위 N, 점수>0만 인정)  — 순서가 비트 번호
SOURCES = [
    ("rp3_150", "s_rp3", 150, False), ("ease_150", "s_ease", 150, False),
    ("bpr_50", "s_bpr", 50, False), ("bpr_100", "s_bpr", 100, False),
    ("lsa_50", "s_lsa", 50, False), ("lsa_100", "s_lsa", 100, False),
    ("st_50", "s_st", 50, False), ("st_100", "s_st", 100, False),
    ("gfcf_50", "s_gfcf", 50, False), ("gfcf_100", "s_gfcf", 100, False),
    ("ials_50", "s_ials", 50, False), ("ials_100", "s_ials", 100, False),
    ("uknn_50", "s_uknn", 50, True), ("sd_50", "s_sd", 50, True),
    ("ord_30", "ord_w30", 30, True),
    ("vae_50", "s_vae", 50, False), ("vae_100", "s_vae", 100, False),  # [V3] Mult-VAE (Liang et al., WWW 2018)
    ("img_50", "mx_fclip", 50, False),  # [V5] 이전에 산 옷과 가장 비슷하게 생긴 상품 (FashionCLIP)
]
BIT = {name: 1 << j for j, (name, *_) in enumerate(SOURCES)}
V5_SOURCES = ["rp3_150", "ease_150", "bpr_50", "lsa_50", "st_50", "ord_30"]  # 최재성 v5와 같은 후보 구성
RANK_COLS = ["s_rp3", "s_ease", "s_rp3_rec", "s_knn", "s_sd", "s_bpr", "s_ials", "s_ease1k", "s_p3", "s_trn",
             "s_trs", "s_lsa", "s_st", "mx_lsa", "mx_st"]  # v5와 동일
RANK_COLS_NEW = ["s_gfcf", "s_uknn", "s_vae", "s_fclip", "mx_fclip", "s_clip", "mx_clip"]
DATE_WINDOWS = (1, 7, 30)
NEW_V2 = ["a_tag", "a_mat"] + [f"d_w{w}" for w in DATE_WINDOWS]
DAY_MS = 86_400_000

TAGS = {  # 상품명에서 뽑는 세부 속성 (사이즈 구분, 대상, 용도, 스타일)
    "plus": r"plus size|\bplus\b|\b[1-5]x\b|\bxxl\b|\bxxxl\b", "maternity": r"maternity|nursing|pregnan",
    "petite": r"\bpetite\b", "bigtall": r"big (&|and) tall|\btall\b", "wide": r"\bwide\b",
    "toddler": r"toddler|baby|infant|newborn", "girls": r"\bgirls?\b", "boys": r"\bboys?\b",
    "men": r"(?<!wo)\bmen'?s?\b", "kids": r"\bkids?\b|youth|junior", "scrubs": r"scrub|medical|nurse",
    "costume": r"costume|cosplay|halloween", "athletic": r"yoga|workout|athletic|running|gym|sport",
    "swim": r"swim|bikini|beach|tankini", "winter": r"winter|thermal|fleece|snow|warm",
    "formal": r"wedding|bridal|prom|formal|cocktail", "work": r"steel toe|safety|work boot|\bwork\b",
    "western": r"western|cowboy|cowgirl", "compression": r"compression",
    "jewelry": r"earring|necklace|bracelet|\bring\b|pendant", "watch": r"\bwatch",
    "bag": r"wallet|handbag|purse|backpack|tote", "socks": r"\bsocks?\b", "hat": r"\bhat\b|\bcap\b|beanie",
    "sunglasses": r"sunglass", "bra": r"\bbra\b|lingerie|panty|panties", "sleepwear": r"pajama|sleepwear|nightgown|robe",
    "vintage": r"vintage|retro|1950s", "boho": r"boho|bohemian", "sexy": r"sexy|club|bodycon",
    "graphic": r"funny|novelty|graphic|christmas",
}
MATERIALS = {  # 특징 문구(features)에서 뽑는 소재
    "cotton": r"cotton", "polyester": r"polyester", "leather": r"leather", "wool": r"\bwool|cashmere", "silk": r"silk|satin",
    "linen": r"linen", "denim": r"denim|jean", "spandex": r"spandex|elastane", "nylon": r"nylon", "rayon": r"rayon|viscose",
    "metal": r"sterling|stainless|gold|silver", "rubber": r"rubber sole", "synthetic": r"synthetic sole",
}


def load_attr_arrays():
    """아이템 x 속성 (0/1 희소 행렬)과, 드문 속성일수록 크게 가중한 dense 행렬."""
    rows = [json.loads(line) for line in open(DATA_DIR / "item_meta.jsonl", encoding="utf-8")]
    rows.sort(key=lambda r: r["item_id"])
    title = pd.Series([(r.get("title") or "").lower() for r in rows])
    feat = pd.Series([" ".join(r.get("features") or []).lower() for r in rows])
    out = {}
    for name, tags, text in (("tag", TAGS, title), ("mat", MATERIALS, feat)):
        T = sp.csr_matrix(np.stack([text.str.contains(p, regex=True).to_numpy() for p in tags.values()], 1)
                          .astype(np.float32))
        w = np.log(N_ITEMS / (np.asarray(T.sum(0)).ravel() + 1)).astype(np.float32)
        out[f"T_{name}"], out[f"Tw_{name}"] = T, np.asarray(T.multiply(w).todense(), dtype=np.float32)
    return out


def src_mask(names) -> int:
    return int(sum(BIT[n] for n in names))


def add_rank_features(F: pd.DataFrame, cols) -> pd.DataFrame:
    """유저 내 순위 r_*와 최댓값 정규화 z_* (후보 집합 안에서 계산 — gnoesj_features와 같은 정의)."""
    g = F.groupby("user_id", sort=False)
    for k in cols:
        name = k if k.startswith("mx_") else k[2:]
        F[f"r_{name}"] = g[k].rank(ascending=False, method="first").astype(np.float32)
        F[f"z_{name}"] = (F[k] / (g[k].transform("max").abs() + 1e-9)).astype(np.float32)
    return F


def _topk_rows(C: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """행마다 값이 큰 k개만 남김."""
    C = C.tocsr()
    keep = np.zeros(C.nnz, bool)
    for r in range(C.shape[0]):
        a, b = C.indptr[r], C.indptr[r + 1]
        if b - a <= k:
            keep[a:b] = True
        else:
            keep[a + np.argpartition(-C.data[a:b], k)[:k]] = True
    C.data[~keep] = 0
    C.eliminate_zeros()
    return C


class FeatureBuilderV2(FeatureBuilder):
    def __init__(self, df: pd.DataFrame, M: dict, gf_k=256, gf_alpha=0.3, uknn_k=100):
        super().__init__(df, M, extra=True)  # v5 구성 전부 (RP3b·EASE·BPR·iALS·전이·순서 이웃 …)
        t = time.time()
        X = self.X
        du = np.asarray(X.sum(1)).ravel() + 1e-9
        di = np.asarray(X.sum(0)).ravel() + 1e-9
        # GF-CF: 차수 정규화 행렬 R̃ = D_u^-½ X D_i^-½ 의 선형 필터(R̃ᵀR̃) + 상위 k개 특이벡터 저역 통과 필터
        Rn = (sp.diags(du ** -0.5) @ X @ sp.diags(di ** -0.5)).tocsr()
        _, _, vt = svds(Rn.astype(np.float64), k=gf_k, random_state=42)
        self.gf_V = vt.T.astype(np.float32)
        self.gf_Rn = Rn.astype(np.float32)
        self.gf_L = (Rn.T @ Rn).astype(np.float32).tocsr()
        self.gf_XD = (X @ sp.diags(di ** -0.5)).astype(np.float32).tocsr()
        self.gf_dih = (di ** 0.5).astype(np.float32)
        self.gf_alpha = gf_alpha
        # UserKNN: 유저 cosine 유사도 상위 k명 → 그 유저들이 본 아이템의 유사도 가중 합
        C = (X @ X.T).tocsr().astype(np.float32)
        C.setdiag(0)
        C.eliminate_zeros()
        C = (sp.diags(du ** -0.5) @ C @ sp.diags(du ** -0.5)).tocsr()
        self.S_uu = _topk_rows(C, uknn_k)
        # [V2] 속성 일치: 유저 이력 중 그 속성을 가진 아이템 비율 (유저 x 속성)
        for name in ("tag", "mat"):
            setattr(self, f"U_{name}", np.asarray((sp.diags(1 / du) @ X @ M[f"T_{name}"]).todense(), dtype=np.float32))
        # [V2] 리뷰 날짜 근접: 유저 활동일(±w일) x 아이템의 날짜별 리뷰 수
        d0 = int(df["timestamp"].min() // DAY_MS)
        day = (df["timestamp"] // DAY_MS - d0).to_numpy()
        n_days = int(day.max()) + 1
        A = sp.csr_matrix((np.ones(len(df), np.float32), (df["user_id"], day)), shape=(N_USERS, n_days))
        self.Dt = sp.csr_matrix((np.ones(len(df), np.float32), (df["item_id"], day)), shape=(N_ITEMS, n_days)).T.tocsr()
        acc, self.A_w = A.copy(), {}
        for sft in range(1, max(DATE_WINDOWS) + 1):
            acc = acc + sp.hstack([A[:, sft:], sp.csr_matrix((N_USERS, sft))]) + sp.hstack(
                [sp.csr_matrix((N_USERS, sft)), A[:, :-sft]])
            if sft in DATE_WINDOWS:
                m = acc.tocsr().copy()
                m.data[:] = 1
                self.A_w[sft] = m
        self.pop_f = np.maximum(di, 1).astype(np.float32)
        log(f"  V2 추가(GF-CF·UserKNN·속성·날짜 근접) 완료 ({time.time() - t:.0f}s)")

    def _scores(self, ub, Xb):
        """배치 유저의 모든 모델 점수 (유저 x 전체 아이템, dense)."""
        S = {
            "s_rp3": (Xb @ self.W_rp3).toarray(),
            "s_ease": Xb @ self.B,
            "s_bpr": self.P[ub] @ self.Q.T + self.bq,
        }
        for k, E in self.emb.items():
            S[f"s_{k}"] = self.U_emb[k][ub] @ E.T
        S["s_gfcf"] = (self.gf_Rn[ub] @ self.gf_L).toarray() + self.gf_alpha * (
            ((self.gf_XD[ub] @ self.gf_V) @ self.gf_V.T) * self.gf_dih)
        S["s_ials"] = self.P_ials[ub] @ self.Q_ials.T
        S["s_uknn"] = (self.S_uu[ub] @ self.X).toarray()
        S["a_tag"] = self.U_tag[ub] @ self.M["Tw_tag"].T
        S["a_mat"] = self.U_mat[ub] @ self.M["Tw_mat"].T
        for w in DATE_WINDOWS:
            S[f"d_w{w}"] = (self.A_w[w][ub] @ self.Dt).toarray() / self.pop_f
        S["s_sd"] = (Xb @ self.W_sd).toarray()
        for k, Sk in self.S_ord.items():
            S[k] = Sk[ub].toarray()
        S["s_rp3_rec"] = (self.Xrec[ub] @ self.W_rp3).toarray()
        S["s_knn"] = (Xb @ self.W_knn).toarray()
        S["s_ease1k"] = Xb @ self.B1k
        S["s_p3"] = (Xb @ self.W_p3).toarray()
        S["s_trn"] = (self.L3[ub] @ self.T).toarray()
        S["s_trs"] = (Xb @ self.Ts).toarray()
        return S

    def _select(self, S, seen_r, seen_c) -> np.ndarray:
        """출처별 상위 N 후보를 골라 (유저 x 아이템) 비트마스크로 반환. GPU가 있으면 torch.topk로 계산."""
        n_rows = len(S["s_rp3"])
        if gpu.cuda_ok():
            import torch

            sr = torch.from_numpy(np.asarray(seen_r, dtype=np.int64)).cuda()
            sc = torch.from_numpy(np.asarray(seen_c, dtype=np.int64)).cuda()
            src = torch.zeros((n_rows, N_ITEMS), dtype=torch.int32, device="cuda")
            for name, k, n, positive in SOURCES:
                A = torch.from_numpy(np.ascontiguousarray(S[k], dtype=np.float32)).cuda()
                A[sr, sc] = -torch.inf
                mask = torch.zeros(A.shape, dtype=torch.bool, device="cuda")
                mask.scatter_(1, torch.topk(A, n, dim=1).indices, True)
                if positive:
                    mask &= A > 0
                src |= mask.to(torch.int32) * BIT[name]
            src[sr, sc] = 0
            return src.cpu().numpy().astype(np.uint32)
        src = np.zeros((n_rows, N_ITEMS), np.uint32)
        for name, k, n, positive in SOURCES:
            A = S[k].astype(np.float32, copy=True)
            A[seen_r, seen_c] = -np.inf
            top = np.argpartition(-A, n, axis=1)[:, :n]
            mask = np.zeros(A.shape, bool)
            np.put_along_axis(mask, top, True, axis=1)
            if positive:
                mask &= A > 0
            src[mask] |= BIT[name]
        src[seen_r, seen_c] = 0
        return src

    def build(self, users, batch=1024) -> pd.DataFrame:
        users = np.asarray(users)
        M = self.M
        parts = []
        t = time.time()
        for s in range(0, len(users), batch):
            ub = users[s:s + batch]
            Xb = self.X[ub]
            seen_r, seen_c = np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices
            S = self._scores(ub, Xb)
            src = self._select(S, seen_r, seen_c)
            r, c = np.nonzero(src)
            f = {"user_id": ub[r].astype(np.int32), "item_id": c.astype(np.int32), "src": src[r, c]}
            for k, A in S.items():
                f[k] = np.asarray(A)[r, c].astype(np.float32)
            # max-sim: 유저 이력 중 가장 비슷한 아이템과의 cosine (gnoesj_features와 동일)
            st, en = np.searchsorted(r, np.arange(len(ub))), np.searchsorted(r, np.arange(len(ub)), "right")
            for k, E in self.emb.items():
                mx = np.empty(len(r), np.float32)
                for j in range(len(ub)):
                    h = Xb.indices[Xb.indptr[j]:Xb.indptr[j + 1]]
                    mx[st[j]:en[j]] = (E[c[st[j]:en[j]]] @ E[h].T).max(axis=1)
                f[f"mx_{k}"] = mx
            for k, U in self.U_attr.items():
                f[f"n_{k}"] = U[ub].toarray()[r, M[k][c]].astype(np.float32)
            for k, U in self.U_attr_l5.items():
                f[f"n_{k}_l5"] = U[ub].toarray()[r, M[k][c]].astype(np.float32)
            parts.append(pd.DataFrame(f))
            if (s // batch) % 5 == 0:
                log(f"    build {s + len(ub):>6}/{len(users)}  ({time.time() - t:.0f}s)")
        F = pd.concat(parts, ignore_index=True)
        del parts

        # 아이템·유저·시간 feature (gnoesj_features와 동일)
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
        F["i_frac_active"] = (F["i_cnt_active"] / np.maximum(self.pop[i], 1)).astype(np.float32)
        F["i_cnt_last90"] = self._window_count(i, self.u_last[u] - 90 * DAY, self.u_last[u] + 90 * DAY)
        return F


class FeatureBuilderV3(FeatureBuilderV2):
    """V2 + Mult-VAE: fold의 학습 이력으로 VAE를 학습해 점수(s_vae)와 후보(vae_50/100)를 더한다."""

    def __init__(self, df: pd.DataFrame, M: dict, vae_epochs=200):
        super().__init__(df, M)
        t = time.time()
        self.vae = gpu.fit_multvae(self.X, epochs=vae_epochs)
        log(f"  V3 Mult-VAE 학습 완료 ({time.time() - t:.0f}s, {vae_epochs} epochs)")

    def _scores(self, ub, Xb):
        S = super()._scores(ub, Xb)
        S["s_vae"] = gpu.vae_scores(self.vae, Xb)
        return S


class FeatureBuilderV5(FeatureBuilderV3):
    """V3 + 상품 이미지 유사도. 모델마다 (FashionCLIP, CLIP)
        s_<m>   : 유저 이미지 프로필(이력 임베딩 평균)과의 cosine
        mx_<m>  : 이력 중 가장 비슷하게 생긴 상품과의 cosine (여러 취향을 가진 유저에서 평균이 흐려지는 문제 보완)
        mxc_<m> : 같은 2단계 카테고리(예: Women > Shoes) 이력 중 최대 cosine — 종류를 통제한 '디자인' 유사도
                  (같은 카테고리 이력이 없으면 -2)
    후보: FashionCLIP 최대유사도 top50 (img_50)."""

    IMG_MODELS = ("fclip", "clip")

    def __init__(self, df: pd.DataFrame, M: dict, vae_epochs=200):
        super().__init__(df, M, vae_epochs=vae_epochs)
        import torch

        t = time.time()
        self._dev = "cuda" if gpu.cuda_ok() else "cpu"
        self._E = {m: torch.from_numpy(images.embed(m)).to(self._dev) for m in self.IMG_MODELS}
        self._cat2 = torch.from_numpy(np.asarray(M["cat2"], dtype=np.int64)).to(self._dev)
        log(f"  V5 이미지 임베딩 준비 ({time.time() - t:.0f}s, {self._dev})")

    def _img_scores(self, Xb):
        import torch

        out = {}
        n = Xb.shape[0]
        for m, E in self._E.items():
            prof, mx, mxc = (np.empty((n, N_ITEMS), np.float32) for _ in range(3))
            for j in range(n):
                h = torch.from_numpy(Xb.indices[Xb.indptr[j]:Xb.indptr[j + 1]].astype(np.int64)).to(self._dev)
                Eh = E[h]
                sim = Eh @ E.T  # (이력 수 x 아이템 수)
                mx[j] = sim.max(0).values.cpu().numpy()
                p = Eh.mean(0)
                prof[j] = (p @ E.T / (p.norm() + 1e-9)).cpu().numpy()
                same = self._cat2[h][:, None] == self._cat2[None, :]
                mxc[j] = torch.where(same, sim, torch.full_like(sim, -2.0)).max(0).values.cpu().numpy()
            out[f"s_{m}"], out[f"mx_{m}"], out[f"mxc_{m}"] = prof, mx, mxc
        return out

    def _scores(self, ub, Xb):
        S = super()._scores(ub, Xb)
        S.update(self._img_scores(Xb))
        return S


def label(F: pd.DataFrame, va: pd.DataFrame) -> pd.DataFrame:
    key = F["user_id"].to_numpy().astype(np.int64) * N_ITEMS + F["item_id"].to_numpy()
    pos = va["user_id"].to_numpy().astype(np.int64) * N_ITEMS + va["item_id"].to_numpy()
    F["y"] = np.isin(key, pos).astype(np.int8)
    return F


def fold_path(outer=None, inner=None) -> Path:
    """outer=None: 제출용(test). inner가 있으면 outer 분할의 tr을 다시 나눈 안쪽 fold."""
    if outer is None:
        return OUTPUT_DIR / "kwonyeonghun_F10_test.pkl"
    return OUTPUT_DIR / (f"kwonyeonghun_F10_o{outer}.pkl" if inner is None else f"kwonyeonghun_F10_o{outer}_i{inner}.pkl")


def load_M():
    M = load_meta_arrays()
    M["st"] = gpu.load_st_embeddings()  # 문장 임베딩 (GPU)
    M.update(load_attr_arrays())
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=None, help="바깥 분할 시드 (train → tr 90% + va 10%)")
    ap.add_argument("--inner", type=int, default=None, help="안쪽 분할 시드 (tr → tr2 90% + va2 10%)")
    ap.add_argument("--only-pos", action="store_true", help="정답이 후보에 하나라도 있는 유저만 저장")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    out = fold_path(None if args.test else args.outer, args.inner)
    if out.exists():
        log(f"이미 있음: {out.name}")
        return
    train = load_train()
    M = load_M()
    log(f"계산 장치: {gpu.device_name()}")
    t = time.time()
    if args.test:
        F = FeatureBuilderV5(train, M).build(load_test_users())
    else:
        tr, va = split_per_user(train, seed=args.outer)
        if args.inner is not None:
            tr, va = split_per_user(tr, seed=args.inner)
        F = label(FeatureBuilderV5(tr, M).build(np.sort(va["user_id"].unique())), va)
        if args.only_pos:
            F = F[F.groupby("user_id")["y"].transform("max") > 0].reset_index(drop=True)
    pd.to_pickle(F, out)
    log(f"저장: {out.name}  {len(F):,}행 x {F.shape[1]}열, 유저당 {len(F) / F['user_id'].nunique():.0f}개  "
        f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
