"""[V10 후보] 학습 없는 그래프 필터 계열(GF-CF·Turbo-CF·BSPM·ChebyCF)을 같은 틀에서 비교 — 단일 모델 Recall@20 — 담당: kwonyeonghun (권영훈)

모두 '정규화한 상품-상품 행렬의 고윳값마다 가중치를 주는 필터'다.
  R̃ = D_u^{-a} X D_i^{-b},  P̃ = R̃ᵀR̃ = V Λ Vᵀ  (상품 19,547개 → 정확한 고유분해)
  점수 s_u = R̃_u V h(Λ) Vᵀ ⊙ d_i^γ  +  α·(X_u D_i^{-b}) V_k V_kᵀ ⊙ d_i^b
     h(λ)=λ, α=0.3, k=256, a=b=0.5, γ=0          → GF-CF (지금 파이프라인 설정)
     h = 다항식 (2λ−λ² 등)                          → Turbo-CF
     h = exp(t(λ−1)) (열 확산 = blurring)           → BSPM의 blurring 부분
     h = 유연한 모양 + 이상적 저역 통과 + 차수 보정(γ) → ChebyCF (체비쇼프 근사 대신 정확한 고유분해로 계산)
fold 42 (tr 90% → va). A 유저로 정규화·필터·α·k·γ를 고르고, B 유저로 평가 (같은 유저에서 고르는 낙관 방지).
기준: EASE λ=200 (파이프라인), EASE λ 격자(A에서 선택), GF-CF 파이프라인 설정.
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ranker as R  # noqa: E402
from ease import fit_ease  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

DEV = "cuda"
CH = 4096


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"], tr["item_id"])), shape=(N_USERS, N_ITEMS))
    X.data[:] = 1
    VA = sp.csr_matrix((np.ones(len(va), np.float32), (va["user_id"], va["item_id"])), shape=(N_USERS, N_ITEMS))
    du = np.asarray(X.sum(1)).ravel() + 1e-9
    di = np.asarray(X.sum(0)).ravel() + 1e-9
    den = {n: np.array([min(len(gt[x]), K) for x in us], float) for n, us in (("A", A), ("B", B))}

    def dense(M, rows):
        return torch.from_numpy(M[rows].toarray()).to(DEV)

    def hits_of(score_fn, us):
        """score_fn(chunk_users, k0, k1) → (len, N_ITEMS) 점수. 유저별 적중 수."""
        out = np.zeros(len(us))
        for s in range(0, len(us), CH):
            ub = us[s:s + CH]
            S = score_fn(ub, s, s + len(ub))
            S[dense(X, ub) > 0] = -torch.inf
            top = torch.topk(S, K, dim=1).indices
            out[s:s + len(ub)] = dense(VA, ub).gather(1, top).sum(1).cpu().numpy()
            del S, top
        return out

    def rc(h, n):
        return h.sum() / den[n].sum()

    # ── 기준: EASE ──
    res = {}
    lam_best, best = None, -1
    for lam in (200, 500, 1000, 2000):
        Bm = torch.from_numpy(fit_ease(X, lam)).to(DEV)
        hA = hits_of(lambda ub, a, b: dense(X, ub) @ Bm, A)
        log(f"EASE λ={lam}: A {rc(hA, 'A'):.5f}")
        if lam == 200:
            res["EASE λ=200 (파이프라인)"] = hits_of(lambda ub, a, b: dense(X, ub) @ Bm, B)
        if rc(hA, "A") > best:
            best, lam_best = rc(hA, "A"), lam
            res["EASE λ 선택"] = hits_of(lambda ub, a, b: dense(X, ub) @ Bm, B)
        del Bm
        torch.cuda.empty_cache()
    log(f"EASE A에서 고른 λ={lam_best}")

    # ── 그래프 필터 ──
    def shapes():
        yield "λ", lambda l: l
        for p in (0.5, 1.5, 2, 3, 4):
            yield f"λ^{p:g}", lambda l, p=p: l.clamp(min=0) ** p
        yield "2λ−λ² (Turbo)", lambda l: 2 * l - l ** 2
        yield "λ+λ²−λ³", lambda l: l + l ** 2 - l ** 3
        for t in (1, 2.5, 5, 10):
            yield f"exp({t:g}(λ−1)) (BSPM 확산)", lambda l, t=t: torch.exp(t * (l - 1))

    overall = (-1, None)
    for a, b in ((0.5, 0.5), (0.5, 0.4), (0.5, 0.6), (0.3, 0.5), (0.7, 0.5)):
        t = time.time()
        Rn = (sp.diags(du ** -a) @ X @ sp.diags(di ** -b)).tocsr().astype(np.float32)
        Pm = torch.from_numpy((Rn.T @ Rn).toarray()).to(DEV)
        lam, V = torch.linalg.eigh(Pm)
        del Pm
        torch.cuda.empty_cache()
        lam, V = lam.flip(0), V.flip(1).contiguous()
        lam = lam / lam[0]  # 최대 고윳값 = 1
        dib = torch.from_numpy(di ** b).float().to(DEV)
        dua = torch.from_numpy(du ** a).float().to(DEV)
        YA = torch.cat([dense(Rn, A[s:s + CH]) @ V for s in range(0, len(A), CH)])
        log(f"[정규화 a={a}, b={b}] 고유분해·투영 {time.time() - t:.0f}s")

        def make(h, alpha, k, gamma, Y, us):
            dg = torch.from_numpy(di ** gamma).float().to(DEV) if gamma else None

            def fn(ub, s0, s1):
                Yb = Y[s0:s1]
                S = (Yb * h) @ V.T
                if dg is not None:
                    S *= dg
                if alpha > 0:
                    S += alpha * ((Yb[:, :k] * dua[torch.from_numpy(ub).to(DEV)][:, None]) @ V[:, :k].T) * dib
                return S
            return fn

        sc = {}
        for name, f in shapes():
            sc[name] = rc(hits_of(make(f(lam), 0, 0, 0, YA, A), A), "A")
        top3 = sorted(sc, key=sc.get, reverse=True)[:3]
        log("  모양 (α=0): " + ", ".join(f"{k} {v:.5f}" for k, v in sorted(sc.items(), key=lambda kv: -kv[1])))
        fdict = dict(shapes())
        cand = {}
        for name in top3 + (["λ"] if "λ" not in top3 else []):
            for alpha in (0, 0.1, 0.3, 1.0):
                for k in ((256,) if alpha == 0 else (64, 128, 256, 512, 1024)):
                    cand[(name, alpha, k, 0)] = rc(hits_of(make(fdict[name](lam), alpha, k, 0, YA, A), A), "A")
        bc = max(cand, key=cand.get)
        for gamma in (-0.3, -0.15, 0.15, 0.3):
            c = (bc[0], bc[1], bc[2], gamma)
            cand[c] = rc(hits_of(make(fdict[c[0]](lam), c[1], c[2], gamma, YA, A), A), "A")
        bc = max(cand, key=cand.get)
        gf = ("λ", 0.3, 256, 0)
        log(f"  A 최고: {bc} {cand[bc]:.5f} | GF-CF 설정 {cand.get(gf, float('nan')):.5f}")
        if cand[bc] > overall[0]:
            YB = torch.cat([dense(Rn, B[s:s + CH]) @ V for s in range(0, len(B), CH)])
            overall = (cand[bc], (a, b) + bc)
            res["그래프 필터 (A에서 선택)"] = hits_of(make(fdict[bc[0]](lam), bc[1], bc[2], bc[3], YB, B), B)
            if (a, b) == (0.5, 0.5):
                res["GF-CF 파이프라인 설정"] = hits_of(make(lam, 0.3, 256, 0, YB, B), B)
            del YB
        elif (a, b) == (0.5, 0.5):
            YB = torch.cat([dense(Rn, B[s:s + CH]) @ V for s in range(0, len(B), CH)])
            res["GF-CF 파이프라인 설정"] = hits_of(make(lam, 0.3, 256, 0, YB, B), B)
            del YB
        del YA, V, lam
        torch.cuda.empty_cache()

    log(f"== B 유저 단일 모델 Recall@20 (그래프 필터 선택: a, b, 모양, α, k, γ = {overall[1]})")
    for k_, h in res.items():
        log(f"  {k_:24s} {rc(h, 'B'):.5f}")
    R.paired("그래프 필터 − GF-CF 파이프라인", res["그래프 필터 (A에서 선택)"], res["GF-CF 파이프라인 설정"], den["B"])
    R.paired("그래프 필터 − EASE λ 선택", res["그래프 필터 (A에서 선택)"], res["EASE λ 선택"], den["B"])
    R.paired("그래프 필터 − EASE λ=200", res["그래프 필터 (A에서 선택)"], res["EASE λ=200 (파이프라인)"], den["B"])
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
