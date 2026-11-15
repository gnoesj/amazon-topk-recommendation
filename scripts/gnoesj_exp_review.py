"""실험: 리뷰 텍스트 임베딩 (20단계) — 담당: gnoesj (최재성)

train_reviews.jsonl의 리뷰(제목+본문) 61.6만 개를 공개 문장 임베딩 모델(bge-small, 아이템 텍스트와 같은 모델)로
한 번 임베딩해 두고, fold마다 그 fold의 학습 이력(tr)에 해당하는 리뷰만 모아서 쓴다 (검증 정답 리뷰는 안 씀 → 누수 없음).
  - 아이템 리뷰 벡터 R_i  : 그 아이템에 달린 리뷰 평균 ("사람들이 실제로 이 상품을 어떻게 말하나")
  - 유저 작성 리뷰 벡터 W_u: 그 유저가 쓴 리뷰 평균 ("이 사람이 뭘 중요하게 쓰나")
  - 유저 리뷰 프로필 P_u   : 유저가 산 아이템들의 R_i 평균
feature: s_rvu = W_u·R_i, s_rvi = P_u·R_i, s_rvx = W_u·(아이템 메타 텍스트 임베딩), mx_rv = max_h R_h·R_i,
         각 순위(r_), 아이템 리뷰 통계(도움돼요 수·구매 인증 비율·리뷰 길이), 유저 리뷰 통계
절차: ① 후보 회수 여지(s_rvu·s_rvi top50이 v5 후보 밖 정답을 얼마나 찾나) ② feature 묶음별 1회
     ③ v5 vs v5+리뷰 시드 3개 paired bootstrap ④ CI 하한 > 0 이면 제출 파일

    python scripts/gnoesj_exp_review.py
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import gnoesj_ranker as R  # noqa: E402
from gnoesj_exp_harness import Bench, add_rank, load_M, log, record, to_X, train  # noqa: E402
from gnoesj_features import FeatureBuilder, load_st_embeddings  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_reviews, load_test_users, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

A3 = dict(num_leaves=31, min_child_samples=300, feature_fraction=0.9, lambda_l2=10.0, learning_rate=0.03)
MODEL = "BAAI/bge-small-en-v1.5"
EMB = OUTPUT_DIR / "gnoesj_review_emb_bge-small.npy"
META = OUTPUT_DIR / "gnoesj_review_meta.npz"
G = {"rvu": ["s_rvu", "r_s_rvu", "s_rvx", "r_s_rvx"],
     "rvi": ["s_rvi", "r_s_rvi", "mx_rv"],
     "stat": ["i_helpful", "i_verified", "i_rvlen", "u_helpful", "u_rvlen"]}
RV = sum(G.values(), [])


def embed_reviews():
    if EMB.exists():
        return dict(np.load(META)), np.load(EMB)
    from sentence_transformers import SentenceTransformer
    rv = load_reviews(["title", "text", "helpful_vote", "verified_purchase"])
    text = (rv["title"].fillna("") + ". " + rv["text"].fillna("").str.slice(0, 1000)).tolist()
    meta = dict(u=rv["user_id"].to_numpy(np.int64), i=rv["item_id"].to_numpy(np.int64),
                helpful=rv["helpful_vote"].fillna(0).to_numpy(np.float32),
                verified=rv["verified_purchase"].astype(float).to_numpy(np.float32),
                tlen=np.log1p(rv["text"].fillna("").str.len().to_numpy(np.float32)))
    del rv
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = 128
    parts, step = [], 50_000
    for s in range(0, len(text), step):
        parts.append(model.encode(text[s:s + step], batch_size=128, normalize_embeddings=True).astype(np.float32))
        log(f"리뷰 임베딩 {min(s + step, len(text)):,}/{len(text):,}")
    E = np.concatenate(parts)
    np.save(EMB, E)
    np.savez(META, **meta)
    return meta, E


def _norm(A):
    A = np.asarray(A, np.float32)
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)


def rowdot(A, ia, B, ib, chunk=400_000):
    out = np.empty(len(ia), np.float32)
    for s in range(0, len(ia), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", A[ia[s:s + chunk]], B[ib[s:s + chunk]])
    return out


def maxsim(u, i, X, Ri):
    """F가 user_id 순으로 정렬돼 있다고 가정 (FeatureBuilder 출력·fold 캐시 모두 그렇다)."""
    assert np.all(np.diff(u) >= 0)
    us, st = np.unique(u, return_index=True)
    en = np.r_[st[1:], len(u)]
    out = np.zeros(len(u), np.float32)
    for uid, s, e in zip(us, st, en):
        h = X.indices[X.indptr[uid]:X.indptr[uid + 1]]
        if len(h):
            out[s:e] = (Ri[i[s:e]] @ Ri[h].T).max(axis=1)
    return out


class Reviews:
    def __init__(self):
        self.meta, self.E = embed_reviews()
        self.key = self.meta["u"] * N_ITEMS + self.meta["i"]
        self.ST = load_st_embeddings()

    def vectors(self, tr):
        """tr(학습 이력)에 해당하는 리뷰만으로 R(아이템), W(유저), P(유저 프로필), 통계."""
        m = np.isin(self.key, tr["user_id"].to_numpy(np.int64) * N_ITEMS + tr["item_id"].to_numpy(np.int64))
        idx = np.flatnonzero(m)
        one = np.ones(len(idx), np.float32)
        Ai = sp.csr_matrix((one, (self.meta["i"][idx], np.arange(len(idx)))), shape=(N_ITEMS, len(idx)))
        Au = sp.csr_matrix((one, (self.meta["u"][idx], np.arange(len(idx)))), shape=(N_USERS, len(idx)))
        Ri, W = _norm(Ai @ self.E[idx]), _norm(Au @ self.E[idx])
        X = to_X(tr)
        P = _norm(X @ Ri)
        ci, cu = np.maximum(np.asarray(Ai.sum(1)).ravel(), 1), np.maximum(np.asarray(Au.sum(1)).ravel(), 1)
        stat = {"i_helpful": np.log1p(Ai @ self.meta["helpful"][idx] / ci),
                "i_verified": Ai @ self.meta["verified"][idx] / ci,
                "i_rvlen": Ai @ self.meta["tlen"][idx] / ci,
                "u_helpful": np.log1p(Au @ self.meta["helpful"][idx] / cu),
                "u_rvlen": Au @ self.meta["tlen"][idx] / cu}
        return Ri, W, P, X, stat

    def add(self, F, tr):
        t = pd.Timestamp.now()
        Ri, W, P, X, stat = self.vectors(tr)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        F["s_rvu"] = rowdot(W, u, Ri, i)
        F["s_rvi"] = rowdot(P, u, Ri, i)
        F["s_rvx"] = rowdot(W, u, self.ST, i)
        F["mx_rv"] = maxsim(u, i, X, Ri)
        for k, v in stat.items():
            F[k] = v[i if k.startswith("i_") else u].astype(np.float32)
        for c in ("s_rvu", "s_rvi", "s_rvx"):
            add_rank(F, c)
        log(f"  리뷰 feature 추가 ({(pd.Timestamp.now() - t).total_seconds():.0f}s)")
        return F


def headroom(rv):
    """B1(16단계)과 같은 측정: 리뷰 점수 top50이 v5 후보 밖 정답을 얼마나 회수하나 (검증 유저 전체)."""
    tr, va = split_per_user(train, seed=SEED)
    F = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v5.pkl")[["user_id", "item_id"]]
    cand = set((F["user_id"].to_numpy(np.int64) * N_ITEMS + F["item_id"].to_numpy()).tolist())
    del F
    gt = gt_from_df(va)
    denom = sum(min(len(v), K) for v in gt.values())
    miss = {u: {i for i in g if u * N_ITEMS + i not in cand} for u, g in gt.items()}
    log(f"[후보 여지] v5 후보 밖 정답 {sum(map(len, miss.values())):,}개 (Recall 분모 {denom:,})")
    Ri, W, P, X, _ = rv.vectors(tr)
    users = np.array(sorted(gt))
    for name, U in [("s_rvu (유저 작성 리뷰)", W), ("s_rvi (리뷰 프로필)", P)]:
        got = 0
        for s in range(0, len(users), 2048):
            ub = users[s:s + 2048]
            S = U[ub] @ Ri.T
            Xb = X[ub]
            S[np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices] = -np.inf
            top = np.argpartition(-S, 50, axis=1)[:, :50]
            got += sum(len(miss[u] & set(top[j].tolist())) for j, u in enumerate(ub))
        log(f"[후보 여지] {name} top50 → 후보 밖 정답 {got:,}개 회수 = recall 상한 +{got / denom:.4f}")
        record(name=f"[리뷰 후보 여지] {name} top50", gain=round(got / denom, 5))


def submit(B, rv, feats, it, name):
    """메모리를 아끼려고 검증용 프레임을 먼저 지운 뒤 전체 fold로 재학습 → test 예측."""
    for a in ("FB", "vB", "trA"):
        delattr(B, a)
    full = pd.concat([R.with_pos(B.folds.pop(42))] + [B.folds.pop(s) for s in list(B.folds)])
    gc.collect()
    ds = lgb.Dataset(full[feats], full["y"]).construct()
    del full
    gc.collect()
    ms = [lgb.train({**R.PARAMS, **A3, "seed": 42 + k}, ds, int(it * 1.1)) for k in range(3)]
    del ds
    log("  제출용 재학습 완료")
    cache = OUTPUT_DIR / "gnoesj_Ft_c150_v5.pkl"
    if cache.exists():
        Ft = pd.read_pickle(cache)
    else:
        cfg = R.VERSIONS["v5"]
        Ft = FeatureBuilder(train, load_M(), extra=cfg["extra"]).build(load_test_users(), n_cand=150,
                                                                      cand_extra=cfg["cand_extra"])
        pd.to_pickle(Ft, cache)
    Ft = rv.add(Ft, train)
    Ft["pred"] = np.mean([m.predict(Ft[feats]) for m in ms], axis=0)
    path = save_submission(R.top_k(Ft, "pred"), load_test_users(), name, seen=user_item_sets(train))
    record(name=f"[제출 파일] {name}", path=str(path))


def main():
    rv = Reviews()
    headroom(rv)
    gc.collect()
    B = Bench(rv.add, version="v5")
    base = [c for c in B.base if c not in RV]

    def seeds(name, feats):
        rs = [B.run(f"{name} (시드 {42 + k})", feats, {**A3, "seed": 42 + k}) for k in range(3)]
        return rs, np.mean([r["pred"] for r in rs], axis=0)

    r0s, p0 = seeds("v5 기준", base)
    for g, cols in G.items():
        r = B.run(f"v5 + 리뷰 {g}만", base + cols, A3)
        B.compare(r0s[0]["pred"], r["pred"], f"리뷰 {g}만 vs v5 (시드 42끼리)")
    rs, p = seeds("v5 + 리뷰 전부", base + RV)
    diff, lo, hi = B.compare(p0, p, "v5 + 리뷰 전부 vs v5 (시드 3개 평균끼리)")
    imp_note = "CI 하한 > 0 → 제출 파일 생성" if lo > 0 else "CI 하한 ≤ 0 → 제출 파일 만들지 않음"
    log(imp_note)
    if lo > 0:
        submit(B, rv, base + RV, int(np.mean([r["it"] for r in rs])), "gnoesj_exp_review_v5")


if __name__ == "__main__":
    main()
