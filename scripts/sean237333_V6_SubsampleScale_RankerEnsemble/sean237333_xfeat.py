"""세 번째 시스템용 추가 feature (최상윤) — 모두 그 fold의 관측 이력(tr)과 제공 메타데이터·리뷰만 사용. 일반 방법론 (순서 정보 무관).

묶음 (학습 때 조합을 바꿔 효과 분리):
  l3q  : L3AE(Moon et al., CIKM 2025) + Qwen3-Embedding-4B — s_l3q(점수), l3q_rank(안 본 전체 상품 중 순위)
         (권영훈 V12 방식: λ=500, γ=300, λF=3). 후보 출처로도 씀(상위 100 중 기존 후보 밖).
  rev  : 리뷰 선호 (박준영 v3 아이디어): 4~5점 / 1~2점 상품의 bge 임베딩 프로필(가중치 1 + verified + log1p(helpful))과
         후보의 cosine, 차이, 프로필 유무; 유저 verified 비율·helpful 평균·리뷰 길이; 가격·상품 평균 평점 선호와의 차이.
  life : 상품 생애 구간 — 다른 유저들의 그 상품 리뷰 기간과 이 유저 활동 기간의 겹침 비율, 떨어진 날수,
         유저 활동 기간 안에 쓰인 그 상품 리뷰 비율.
  txt  : 리뷰 본문 신호 — 유저의 선물 언급 비율, 사이즈 문제 언급 비율, 후보와 같은 제품(제목 앞부분, 색·사이즈 제거)을
         이미 산 수(다른 변형), 후보 부서(Department)의 유저 이력 비중.
  rcf  : 평점 조건부 CF — 같은 EASE(λ=300, 관측 이력 전체)에 유저의 4~5점 상품만 / 1~2점 상품만 넣은 점수.
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ease import fit_ease  # noqa: E402

from src.config import DATA_DIR, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402

DEV = "cuda"
DAY = 86_400_000
P_L3 = dict(lam=500.0, lam_f=3.0, gam=300.0)
GROUPS = {
    "l3q": ["s_l3q", "l3q_rank", "l3q_new"],
    "rev": ["rp_pos", "rp_neg", "rp_diff", "rp_has_pos", "rp_has_neg", "u_verified", "u_helpful", "u_revlen", "rp_price_z", "rp_rating_d"],
    "life": ["lc_overlap", "lc_gap", "lc_inside"],
    "txt": ["u_gift", "u_size", "sib_cnt", "dept_share"],
    "rcf": ["s_ease_pos", "s_ease_neg"],
}
GIFT = re.compile(r"\bgift\b|\bfor my (husband|wife|son|daughter|kids?|grand\w*|mom|mother|dad|father|boyfriend|girlfriend|sister|brother|niece|nephew)\b|\bbought (this|these|it|them) for\b", re.I)
SIZE = re.compile(r"runs? (small|large|big|narrow|wide)|size (up|down)|too (small|big|tight|large|loose|short|long)|order(ed)? a (size|half size)", re.I)
COLOR = r"\b(black|white|red|blue|green|pink|grey|gray|brown|navy|beige|purple|yellow|orange|khaki|silver|gold)\b"


# ── 고정(fold와 무관) 자료 ─────────────────────────────────────────────
def _inv_spd(A):
    L = torch.linalg.cholesky(A)
    P = torch.cholesky_inverse(L)
    del L
    return P


def semantic_matrix(E, lam_f=P_L3["lam_f"]):
    """S = EASE(FFᵀ, λF) — 텍스트만으로 본 상품-상품 가중치 (fold와 무관)."""
    E = torch.from_numpy(np.asarray(E, np.float32)).to(DEV)
    E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-9)
    A = E @ E.T
    del E
    A.diagonal().add_(lam_f)
    P = _inv_spd(A)
    del A
    S = P / (-P.diagonal())[None, :]
    del P
    S.fill_diagonal_(0)
    return S


class Static:
    """상품 메타·리뷰 본문 처리 (한 번)."""

    def __init__(self):
        meta = [json.loads(line) for line in open(DATA_DIR / "item_meta.jsonl", encoding="utf-8")]
        meta = sorted(meta, key=lambda d: int(d["item_id"]))
        titles = [(d.get("title") or "").lower() for d in meta]
        base = [re.sub(COLOR, "", re.sub(r"\b(size|sz)\b.*$", "", t)).strip()[:60] for t in titles]
        self.family = pd.factorize(pd.Series(base))[0]
        self.price = pd.to_numeric(pd.Series([d.get("price") for d in meta]), errors="coerce").to_numpy(np.float64)
        self.avg_rating = pd.to_numeric(pd.Series([d.get("average_rating") for d in meta]), errors="coerce").to_numpy(np.float64)
        dept = []
        for d in meta:
            det = d.get("details")
            if isinstance(det, str):
                try:
                    det = ast.literal_eval(det)
                except (ValueError, SyntaxError):
                    det = {}
            dept.append(((det or {}).get("Department") or "").lower())
        self.dept = pd.factorize(pd.Series(dept))[0]
        E = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
        self.E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        rv = pd.read_json(DATA_DIR / "train_reviews.jsonl", lines=True)
        txt = (rv["title"].fillna("") + " " + rv["text"].fillna("")).astype(str)
        self.reviews = pd.DataFrame({"user_id": rv["user_id"].to_numpy(), "item_id": rv["item_id"].to_numpy(),
                                     "helpful": np.log1p(rv["helpful_vote"].fillna(0).to_numpy(np.float32)),
                                     "verified": rv["verified_purchase"].fillna(False).astype(np.float32).to_numpy(),
                                     "len": np.log1p(txt.str.len().to_numpy(np.float32)),
                                     "gift": txt.str.contains(GIFT).astype(np.float32).to_numpy(),
                                     "size": txt.str.contains(SIZE).astype(np.float32).to_numpy()})
        from sean237333_qwen_emb import load as load_qwen
        self.S_sem = semantic_matrix(load_qwen())


# ── fold별 맥락 ────────────────────────────────────────────────────────
class Ctx:
    """tr(그 fold 관측 이력: user_id·item_id·rating·timestamp)로 만든 맥락."""

    def __init__(self, tr, st: Static):
        self.st = st
        u, i = tr["user_id"].to_numpy(), tr["item_id"].to_numpy()
        r, t = tr["rating"].to_numpy(), tr["timestamp"].to_numpy(np.int64)
        X = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
        X.data[:] = 1
        self.X = X.tocsr()
        self.L = np.asarray(self.X.sum(1)).ravel()
        # L3AE-Qwen
        G = torch.from_numpy((self.X.T @ self.X).toarray()).to(DEV)
        A = G.clone()
        A.diagonal().add_(P_L3["lam"] + P_L3["gam"])
        P = _inv_spd(A)
        del A
        G.add_(P_L3["gam"] * st.S_sem)
        M = P @ G
        del G
        self.B_l3 = M - P * (M.diagonal() / P.diagonal())[None, :]
        del M, P
        self.B_l3.fill_diagonal_(0)
        # 평점 조건부 EASE
        self.B_ease = torch.from_numpy(fit_ease(self.X, 300.0)).to(DEV)
        self.Xpos = sp.csr_matrix(((r >= 4).astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
        self.Xneg = sp.csr_matrix(((r <= 2).astype(np.float32), (u, i)), shape=(N_USERS, N_ITEMS))
        # 리뷰 선호 (관측 이력의 리뷰만)
        rv = st.reviews.merge(pd.DataFrame({"user_id": u, "item_id": i, "rating": r}), on=["user_id", "item_id"])
        w = 1 + rv["verified"].to_numpy() + rv["helpful"].to_numpy()
        for nm, m in (("pos", rv["rating"].to_numpy() >= 4), ("neg", rv["rating"].to_numpy() <= 2)):
            W = sp.csr_matrix((w[m], (rv["user_id"].to_numpy()[m], rv["item_id"].to_numpy()[m])), shape=(N_USERS, N_ITEMS))
            Pf = np.asarray(W @ st.E)
            n = np.linalg.norm(Pf, axis=1, keepdims=True)
            setattr(self, f"prof_{nm}", Pf / np.maximum(n, 1e-9))
            setattr(self, f"has_{nm}", (n.ravel() > 0).astype(np.float32))
        g = rv.groupby("user_id")
        self.u_stat = pd.DataFrame({"u_verified": g["verified"].mean(), "u_helpful": g["helpful"].mean(), "u_revlen": g["len"].mean(),
                                    "u_gift": g["gift"].mean(), "u_size": g["size"].mean()}).reindex(np.arange(N_USERS)).to_numpy(np.float32)
        lp = np.log1p(st.price)
        ui = pd.DataFrame({"user_id": u, "lp": lp[i], "ar": st.avg_rating[i]})
        gg = ui.groupby("user_id")
        self.u_lp_mean = gg["lp"].mean().reindex(np.arange(N_USERS)).to_numpy(np.float32)
        self.u_lp_std = gg["lp"].std().reindex(np.arange(N_USERS)).fillna(0).to_numpy(np.float32)
        self.u_ar_mean = gg["ar"].mean().reindex(np.arange(N_USERS)).to_numpy(np.float32)
        # 생애 구간
        self.u_first = pd.Series(t).groupby(u).min().reindex(np.arange(N_USERS)).to_numpy(np.float64)
        self.u_last = pd.Series(t).groupby(u).max().reindex(np.arange(N_USERS)).to_numpy(np.float64)
        self.i_first = pd.Series(t).groupby(i).min().reindex(np.arange(N_ITEMS)).to_numpy(np.float64)
        self.i_last = pd.Series(t).groupby(i).max().reindex(np.arange(N_ITEMS)).to_numpy(np.float64)
        o = np.lexsort((t, i))
        self.key_sorted = i[o].astype(np.int64) * 10**13 + t[o]
        self.i_pop = np.bincount(i, minlength=N_ITEMS).astype(np.float64)
        # 같은 제품 변형·부서 비중
        self.U_fam = (self.X @ sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), st.family)))).tocsr()
        self.U_dept = (self.X @ sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), st.dept)))).tocsr()

    def l3_scores(self, users):
        xs = torch.from_numpy(self.X[np.asarray(users)].toarray()).to(DEV)
        S = xs @ self.B_l3
        S[xs > 0] = -torch.inf
        return S


def score_rank(F, score_fn, s_name, r_name, chunk=1024):
    """후보 행마다 점수와 '안 본 전체 상품 중 순위'(1 = 최고). score_fn(users) → (유저 × 상품) 텐서(본 상품 −inf).
    유저 블록마다 −점수를 정렬하고, 후보 점수를 (유저, 후보 위치) 행렬로 펴서 행 단위 searchsorted (E14.add_feats와 같은 방식)."""
    u = F["user_id"].to_numpy()
    i = F["item_id"].to_numpy()
    s_out = np.empty(len(F), np.float32)
    r_out = np.empty(len(F), np.float32)
    order = np.argsort(u, kind="stable")
    us, starts = np.unique(u[order], return_index=True)
    bounds = np.r_[starts, len(order)]
    for a in range(0, len(us), chunk):
        b = min(a + chunk, len(us))
        ub = us[a:b]
        rows = order[bounds[a]:bounds[b]]
        lu = np.searchsorted(ub, u[rows])
        lp = np.arange(len(rows)) - (bounds[a:b] - bounds[a])[lu]
        S = score_fn(ub)
        lu_t = torch.from_numpy(lu).to(DEV)
        sv = S[lu_t, torch.from_numpy(i[rows].astype(np.int64)).to(DEV)]
        neg = torch.sort(-S, dim=1).values
        del S
        V = torch.full((len(ub), int(lp.max()) + 1), torch.inf, device=DEV)
        lp_t = torch.from_numpy(lp).to(DEV)
        V[lu_t, lp_t] = -sv
        cnt = torch.searchsorted(neg, V, right=False)
        s_out[rows] = sv.float().cpu().numpy()
        r_out[rows] = cnt[lu_t, lp_t].float().cpu().numpy() + 1
        del neg, V, cnt
    F[s_name] = s_out
    F[r_name] = r_out
    return F


def add_xfeats(F, cx: Ctx, new_bit=0):
    """F(user_id·item_id·src)에 모든 묶음 feature를 제자리에서 붙임."""
    st = cx.st
    u = F["user_id"].to_numpy()
    i = F["item_id"].to_numpy()
    F = score_rank(F, cx.l3_scores, "s_l3q", "l3q_rank", chunk=1024)
    F["l3q_new"] = ((F["src"].to_numpy().astype(np.int64) & new_bit) != 0).astype(np.float32) if new_bit else 0.0
    # rev
    pp, pn = np.empty(len(F), np.float32), np.empty(len(F), np.float32)
    for a in range(0, len(F), 500_000):   # (행 × 384) 배열을 한 번에 만들지 않도록 나눠 계산
        sl = slice(a, a + 500_000)
        Ei = st.E[i[sl]]
        pp[sl] = (cx.prof_pos[u[sl]] * Ei).sum(1)
        pn[sl] = (cx.prof_neg[u[sl]] * Ei).sum(1)
        del Ei
    F["rp_pos"], F["rp_neg"], F["rp_diff"] = pp.astype(np.float32), pn.astype(np.float32), (pp - pn).astype(np.float32)
    F["rp_has_pos"], F["rp_has_neg"] = cx.has_pos[u], cx.has_neg[u]
    us = cx.u_stat[u]
    for j, c in enumerate(["u_verified", "u_helpful", "u_revlen", "u_gift", "u_size"]):
        F[c] = us[:, j]
    F["rp_price_z"] = (np.abs(np.log1p(st.price[i]) - cx.u_lp_mean[u]) / (cx.u_lp_std[u] + 0.1)).astype(np.float32)
    F["rp_rating_d"] = (st.avg_rating[i] - cx.u_ar_mean[u]).astype(np.float32)
    # life
    uf, ul, itf, itl = cx.u_first[u], cx.u_last[u], cx.i_first[i], cx.i_last[i]
    span = np.maximum(ul - uf, DAY)
    ov = np.clip(np.minimum(ul, itl) - np.maximum(uf, itf), 0, None)
    F["lc_overlap"] = (ov / span).astype(np.float32)
    gap = np.where(itl < uf, (itl - uf) / DAY, np.where(itf > ul, (itf - ul) / DAY, 0.0))
    F["lc_gap"] = gap.astype(np.float32)
    lo = np.searchsorted(cx.key_sorted, i.astype(np.int64) * 10**13 + np.nan_to_num(uf, nan=0).astype(np.int64), side="left")
    hi = np.searchsorted(cx.key_sorted, i.astype(np.int64) * 10**13 + np.nan_to_num(ul, nan=0).astype(np.int64), side="right")
    F["lc_inside"] = ((hi - lo) / np.maximum(cx.i_pop[i], 1)).astype(np.float32)
    # txt
    F["sib_cnt"] = (np.asarray(cx.U_fam[u, st.family[i]]).ravel() - np.asarray(cx.X[u, i]).ravel()).astype(np.float32)
    F["dept_share"] = (np.asarray(cx.U_dept[u, st.dept[i]]).ravel() / np.maximum(cx.L[u], 1)).astype(np.float32)
    # rcf
    for nm, Xr in (("s_ease_pos", cx.Xpos), ("s_ease_neg", cx.Xneg)):
        out = np.empty(len(F), np.float32)
        order = np.argsort(u, kind="stable")
        us_, starts = np.unique(u[order], return_index=True)
        bounds = np.r_[starts, len(order)]
        for a in range(0, len(us_), 2048):
            ub = us_[a:a + 2048]
            S = torch.from_numpy(Xr[ub].toarray()).to(DEV) @ cx.B_ease
            rows = order[bounds[a]:bounds[min(a + 2048, len(us_))]]
            lu = torch.from_numpy(np.searchsorted(ub, u[rows])).to(DEV)
            out[rows] = S[lu, torch.from_numpy(i[rows].astype(np.int64)).to(DEV)].cpu().numpy()
            del S
        F[nm] = out
    torch.cuda.empty_cache()
    return F
