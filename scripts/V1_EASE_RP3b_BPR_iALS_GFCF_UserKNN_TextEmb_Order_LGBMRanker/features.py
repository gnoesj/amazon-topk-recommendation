"""2단계 랭커 v6용 후보·feature — 담당: kwonyeonghun (권영훈)

gnoesj(최재성)의 FeatureBuilder(v5, scripts/gnoesj_features.py)를 그대로 상속해 확장합니다.
  - 새 모델 점수: GF-CF (Shen et al., CIKM 2021 — 차수 정규화 + 저역 통과 필터), UserKNN (L13 user-user CF)
  - 후보 출처 확대: BPR·LSA·문장 임베딩 top50 → top100, GF-CF·iALS·UserKNN·같은 날 동시구매 추가
  - 후보마다 '어느 출처가 뽑았는지' 비트마스크(src)를 남겨, 한 번 만든 fold로 후보 구성을 바꿔가며 비교
  - 유저 내 순위(r_*)·정규화(z_*) feature는 후보 구성이 정해진 뒤 add_rank_features()로 계산

    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/features.py --seed 42            # 검증 fold (전체 유저)
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/features.py --seed 1 --only-pos  # 추가 fold (정답이 후보에 있는 유저만)
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/features.py --test               # 제출용 (전체 train → test 유저)
"""
import argparse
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
from gnoesj_features import DAY, FeatureBuilder, load_meta_arrays, log  # noqa: E402
from ease import fit_ease as fit_ease_fast  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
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
]
BIT = {name: 1 << j for j, (name, *_) in enumerate(SOURCES)}
V5_SOURCES = ["rp3_150", "ease_150", "bpr_50", "lsa_50", "st_50", "ord_30"]  # 최재성 v5와 같은 후보 구성
RANK_COLS = ["s_rp3", "s_ease", "s_rp3_rec", "s_knn", "s_sd", "s_bpr", "s_ials", "s_ease1k", "s_p3", "s_trn",
             "s_trs", "s_lsa", "s_st", "mx_lsa", "mx_st"]  # v5와 동일
RANK_COLS_NEW = ["s_gfcf", "s_uknn"]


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


class FeatureBuilderV6(FeatureBuilder):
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
        log(f"  v6 추가 모델(GF-CF·UserKNN) 완료 ({time.time() - t:.0f}s)")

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
            return src.cpu().numpy().astype(np.uint16)
        src = np.zeros((n_rows, N_ITEMS), np.uint16)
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


def label(F: pd.DataFrame, va: pd.DataFrame) -> pd.DataFrame:
    key = F["user_id"].to_numpy().astype(np.int64) * N_ITEMS + F["item_id"].to_numpy()
    pos = va["user_id"].to_numpy().astype(np.int64) * N_ITEMS + va["item_id"].to_numpy()
    F["y"] = np.isin(key, pos).astype(np.int8)
    return F


def fold_path(seed=None) -> Path:
    return OUTPUT_DIR / ("kwonyeonghun_F6_test.pkl" if seed is None else f"kwonyeonghun_F6_s{seed}.pkl")


def load_M():
    M = load_meta_arrays()
    M["st"] = gpu.load_st_embeddings()  # 문장 임베딩 (GPU)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--only-pos", action="store_true", help="정답이 후보에 하나라도 있는 유저만 저장 (추가 fold용)")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    train = load_train()
    M = load_M()
    log(f"계산 장치: {gpu.device_name()}")
    t = time.time()
    if args.test:
        fb = FeatureBuilderV6(train, M)
        F = fb.build(load_test_users())
        out = fold_path(None)
    else:
        tr, va = split_per_user(train, seed=args.seed)
        fb = FeatureBuilderV6(tr, M)
        F = label(fb.build(np.sort(va["user_id"].unique())), va)
        if args.only_pos:
            F = F[F.groupby("user_id")["y"].transform("max") > 0].reset_index(drop=True)
        out = fold_path(args.seed)
    del fb
    pd.to_pickle(F, out)
    log(f"저장: {out.name}  {len(F):,}행 x {F.shape[1]}열, 유저당 {len(F) / F['user_id'].nunique():.0f}개  "
        f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
