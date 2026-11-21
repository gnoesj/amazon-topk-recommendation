"""[V12 ②] 강한 점수 모델(L3AE-Qwen4B)의 상위 목록을 후보 출처로 추가 — fold 3개 XGBoost 확인 실험 — 담당: kwonyeonghun (권영훈)

근거(사전 측정, fold 42 B 유저): L3AE-Qwen4B 상위 100 중 V10 후보 밖 상품 = 유저당 19.4개, 그 안 정답 357개,
  정밀도 0.102% = 기존 후보 정밀도(0.0715%)의 1.43배 (상위 50: 6.6개·149개·1.74배, 상위 20: 1.6개·53개·2.54배).
  예전에 실패한 후보 추가(협업 출처의 깊은 순위 101~1000위)는 기존 대비 0.3~0.7배였음 → 종류가 다른 후보.
설계: 특징 생성기(features.FeatureBuilderV3)에 출처 하나(l3q_100 = L3AE-Qwen4B 점수 상위 100)를 더해 fold 42·1·2를 다시 만들고,
  같은 결과에서 세 갈래를 나눔 → 다른 무작위 요소 없이 후보 추가 효과만 비교:
    base = 기존 출처 17개로 뽑힌 행만 (지금 V10과 같은 후보)
    c50  = base + 새 출처로만 들어온 행 중 L3AE 전체 순위 50 이내
    c100 = base + 새 출처로만 들어온 행 전부
  세 갈래 모두 같은 특징 102개 = V10 특징 100개 (기본 98 + FREEDOM 2) + s_l3q (L3AE-Qwen 점수) + l3q_rank (전체 순위).
  순위 특징(r_·z_)은 갈래마다 그 갈래의 후보 안에서 다시 계산 (후보가 늘면 기존 행 순위도 바뀌는 실제 효과 포함).
  FREEDOM 특징은 V10 fold 임베딩(V10_freedom/emb_o*.npz)으로 세 갈래 모두 같은 방식으로 다시 계산.
  학습 = 각 fold A 유저 (정답이 그 갈래 후보에 있는 유저만, 오답 20% 표본 — 표본 여부는 (fold, 유저, 상품) 해시로 정해
  갈래끼리 같은 행은 같은 결과), 조기 종료 = fold 42 B 표본, 평가 = fold 42 B 유저 전체 후보 (분모는 전체 정답).
판정(미리 정함): c50 또는 c100이 base보다 +0.6% 이상 (FREEDOM 특징 때와 같은 기준).
"""
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import features as FT  # noqa: E402
import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from l3ae import L3AE  # noqa: E402
from qwen_emb import load_qwen_embeddings  # noqa: E402
from sideease_check import ease_from_gram  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = [42, 1, 2]
SEEDS = (42, 43)
N_NEW = 100
LF_QWEN = 3.0  # emb_check.py에서 fold 42 A 유저로 고른 값
D = OUTPUT_DIR / "V12_cand"
NEWBIT = np.uint32(1 << len(FT.SOURCES))
ARMS = ("base", "c50", "c100")
CH = 2048


class BuilderL3(FT.FeatureBuilderV3):
    """V3 생성기 + 출처 하나: L3AE-Qwen 점수(s_l3q) 상위 N_NEW. s_l3q는 모든 후보 행의 특징으로도 남음."""

    def __init__(self, df, M, B_l3):
        super().__init__(df, M)
        self.B_l3 = B_l3

    def _scores(self, ub, Xb):
        S = super()._scores(ub, Xb)
        xs = torch.from_numpy(Xb.toarray()).cuda()
        S["s_l3q"] = (xs @ self.B_l3).cpu().numpy()
        del xs
        return S

    def _select(self, S, seen_r, seen_c):
        src = super()._select(S, seen_r, seen_c)
        A = torch.from_numpy(np.ascontiguousarray(S["s_l3q"], dtype=np.float32)).cuda()
        A[torch.from_numpy(np.asarray(seen_r, np.int64)).cuda(), torch.from_numpy(np.asarray(seen_c, np.int64)).cuda()] = -torch.inf
        top = torch.topk(A, N_NEW, dim=1).indices.cpu().numpy()
        del A
        src[np.repeat(np.arange(len(top)), N_NEW), top.ravel()] |= NEWBIT
        src[seen_r, seen_c] = 0
        return src


@torch.no_grad()
def score_rank(score_fn, u, i):
    """score_fn(유저 배열) → (유저 x 전체 상품) 점수 (본 상품 −inf). 행 (u, i)의 점수와 전체 순위."""
    u, i = np.asarray(u), np.asarray(i)
    s_out, r_out = np.empty(len(u), np.float32), np.empty(len(u), np.float32)
    order = np.argsort(u, kind="stable")
    us, start = np.unique(u[order], return_index=True)
    end = np.r_[start[1:], len(u)]
    for c in range(0, len(us), CH):
        ub = us[c:c + CH]
        S = score_fn(ub)
        idx = torch.argsort(S, dim=1, descending=True)
        rank = torch.empty_like(idx, dtype=torch.int32)
        rank.scatter_(1, idx, torch.arange(1, S.shape[1] + 1, device="cuda", dtype=torch.int32).expand_as(idx))
        del idx
        rows = order[start[c]:end[min(c + CH, len(us)) - 1]]
        li = torch.from_numpy(np.searchsorted(ub, u[rows])).cuda()
        ii = torch.from_numpy(i[rows].astype(np.int64)).cuda()
        s_out[rows] = S[li, ii].cpu().numpy()
        r_out[rows] = rank[li, ii].float().cpu().numpy()
        del S, rank
    return s_out, r_out


def freedom_fn(npz, X):
    z = np.load(npz)
    U = torch.from_numpy(z["U"].astype(np.float32)).cuda()
    I = torch.from_numpy(z["I"].astype(np.float32)).cuda()

    def fn(ub):
        S = U[torch.from_numpy(ub.astype(np.int64)).cuda()] @ I.T
        S[torch.from_numpy(X[ub].toarray()).cuda() > 0] = -torch.inf
        return S
    return fn


def keep_hash(o, u, i, rate=MF.NEG_RATE):
    key = ((np.uint64(o) * np.uint64(N_USERS) + u.astype(np.uint64)) * np.uint64(N_ITEMS) + i.astype(np.uint64))
    h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h % np.uint64(1 << 24)).astype(np.float64) / (1 << 24) < rate


def sampled(G, o):
    G = R.with_pos(G)
    y = G["y"].to_numpy() == 1
    return G[y | keep_hash(o, G["user_id"].to_numpy(), G["item_id"].to_numpy())].reset_index(drop=True)


def prepare(train, M, A, S_q):
    for o in FOLDS:
        outs = [D / f"o{o}_A_{a}.pkl" for a in ARMS] + (
            [D / f"o42_Bsub_{a}.pkl" for a in ARMS] + [D / f"o42_Beval_{a}.pkl" for a in ARMS] if o == SEED else [])
        if all(q.exists() for q in outs):
            log(f"fold {o}: 이미 있음")
            continue
        t = time.time()
        tr, va = split_per_user(train, seed=o)
        l3 = L3AE(tr, S=S_q)
        users = np.arange(N_USERS) if o == SEED else np.sort(A)
        b = BuilderL3(tr, M, l3.B)
        F = FT.label(b.build(users), va)
        X = b.X
        del b
        gc.collect()
        F["l3q_rank"] = score_rank(l3.scores, F["user_id"].to_numpy(), F["item_id"].to_numpy())[1]
        del l3
        torch.cuda.empty_cache()
        F["fr_s"], F["fr_rank"] = score_rank(freedom_fn(OUTPUT_DIR / "V10_freedom" / f"emb_o{o}.npz", X),
                                             F["user_id"].to_numpy(), F["item_id"].to_numpy())
        torch.cuda.empty_cache()
        src = F["src"].to_numpy().astype(np.uint32)
        new_only = (src & ~NEWBIT) == 0
        in50 = F["l3q_rank"].to_numpy() <= 50
        keep = {"base": ~new_only, "c50": ~new_only | in50, "c100": np.ones(len(F), bool)}
        y = F["y"].to_numpy() == 1
        log(f"fold {o}: 생성 {len(F):,}행 ({time.time() - t:.0f}s) | 새 출처로만 들어온 행 {new_only.sum():,} "
            f"(유저당 {new_only.sum() / len(users):.1f}개, 정답 {int((new_only & y).sum()):,}) | 기존 행 정답 {int((~new_only & y).sum()):,}")
        isA = np.isin(F["user_id"].to_numpy(), A)
        for a in ARMS:
            G = FT.add_rank_features(F[keep[a] & isA].reset_index(drop=True), R.RANKED)
            pd.to_pickle(sampled(G, o), D / f"o{o}_A_{a}.pkl")
            del G
            if o == SEED:
                G = FT.add_rank_features(F[keep[a] & ~isA].reset_index(drop=True), R.RANKED)
                pd.to_pickle(sampled(G, o), D / f"o42_Bsub_{a}.pkl")
                pd.to_pickle(G, D / f"o42_Beval_{a}.pkl")
                del G
            gc.collect()
        del F
        gc.collect()
        log(f"fold {o}: 갈래 3개 저장 ({time.time() - t:.0f}s)")


def main():
    import xgboost as xgb

    t0 = time.time()
    D.mkdir(exist_ok=True)
    train = load_train()
    tu = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(tu), len(tu) // 2, replace=False)  # V8~V10과 같은 A 유저
    E = torch.from_numpy(load_qwen_embeddings("4B")).cuda()
    E = E / E.norm(dim=1, keepdim=True)
    S_q = ease_from_gram(E @ E.T, LF_QWEN)
    del E
    torch.cuda.empty_cache()
    prepare(train, FT.load_M(), A, S_q)
    del S_q
    torch.cuda.empty_cache()

    feats = R.feats_of(pd.read_pickle(D / f"o{SEED}_A_base.pkl").iloc[:5], "raw")
    orig = R.feats_of(pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_F9_o42_Asub20f.pkl").iloc[:5], "raw")
    assert set(orig) <= set(feats) and set(feats) - set(orig) == {"s_l3q", "l3q_rank"}, (set(orig) ^ set(feats))
    log(f"특징 {len(feats)}개 (V10 100개 + s_l3q, l3q_rank)")
    for a in ARMS:
        (D / a).mkdir(exist_ok=True)
        MF.train_xgb(D / a, [D / f"o{o}_A_{a}.pkl" for o in FOLDS], feats, SEEDS, D / f"o42_Bsub_{a}.pkl")

    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    usB = np.array(sorted(set(gt) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    ngt = sum(len(gt[x]) for x in usB)

    def hits_of(model_arm, eval_arm):
        E_ = pd.read_pickle(D / f"o42_Beval_{eval_arm}.pkl")
        p = np.zeros(len(E_))
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(D / model_arm / f"xgb_s{s}.json")
            nt = int((D / model_arm / f"xgb_s{s}.trees").read_text())
            for a in range(0, len(E_), 2_000_000):
                d = xgb.DMatrix(E_.iloc[a:a + 2_000_000][feats].to_numpy(np.float32), feature_names=list(feats))
                p[a:a + 2_000_000] += m.predict(d, iteration_range=(0, nt))
        u, i = E_["user_id"].to_numpy(), E_["item_id"].to_numpy()
        cover = int(E_["y"].sum())
        del E_
        rec = R.top_k(u, i, p)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float), cover

    H = {}
    for a in ARMS:
        H[a], cover = hits_of(a, a)
        log(f"  {a}: Recall@20 {H[a].sum() / den.sum():.5f} | 후보 안 정답 {cover:,}/{ngt:,} ({cover / ngt:.1%})")
    h_old, _ = hits_of("base", "c100")
    log(f"  참고: base 모델(재학습 없음)로 c100 후보 순위 → Recall@20 {h_old.sum() / den.sum():.5f}")
    m = xgb.Booster()
    m.load_model(D / "c100" / "xgb_s42.json")
    imp = m.get_score(importance_type="gain")
    tot = sum(imp.values())
    log("  c100 중요도 상위: " + ", ".join(f"{k} {v / tot:.3f}" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:10]))
    np.save(D / "hits_B.npy", np.stack([usB, H["base"], H["c50"], H["c100"], den]))
    R.paired("c50 − base (후보 추가: L3AE 상위 50)", H["c50"], H["base"], den)
    R.paired("c100 − base (후보 추가: L3AE 상위 100)", H["c100"], H["base"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
