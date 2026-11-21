"""[V12 후보 ①] 내용 정보를 넣은 EASE — 단일 모델 비교 (fold 42) — 담당: kwonyeonghun (권영훈)

근거: 재현성 연구들에서 EASE 계열이 가장 강한 기준선 (Dacrema et al. 2019, Anelli et al. 2022). 이 계열에 상품 내용을 넣은 방법:
  CEASE    (Jeunen et al., RecSys 2020): 상품 속성(브랜드·leaf·cat2·Department)을 가상 유저 행으로 쌓아 EASE.
           G' = XᵀX + α²·T Tᵀ (T = 상품×속성, 속성마다 1/√빈도로 가중) → EASE 닫힌 해.
  ADD-EASE (같은 논문): 구매 EASE + β·속성 EASE (속성을 유저로 본 EASE).
  L3AE     (Moon et al., CIKM 2025): ① 텍스트 임베딩 F에 EASE → 의미 상품-상품 행렬 S
           ② min ||X − XB||² + λ||B||² + γ||B − S||², diag(B) = 0 의 닫힌 해:
              P = (XᵀX + (λ+γ)I)⁻¹, M = P(XᵀX + γS), B = M − P·diag(M_jj / P_jj)
           논문은 LLM 임베딩, 여기서는 범용 bge-small (대회 규칙).
목적: 정답의 63%가 구매 50회 이하 비인기 상품이고 72%가 후보 밖 → 구매 기록만 쓰는 EASE보다 비인기·후보 밖 정답을 더 찾는가.
설정: 하이퍼파라미터는 A 유저 표본 6,000명의 Recall@50으로 고르고, 평가는 B 유저 18,022명 (ssm_check.py와 같은 나눔·지표).
  지표: Recall@20·@50·@100, 비인기(로컬 train 구매 ≤ 50회) 정답 Recall@100, V10 후보(유저당 약 647개) 밖 새 정답 수 (상위 50·100).
미리 정한 통과 기준: 일반 EASE(λ 선택)보다 Recall@20·@100이 높고, 후보 밖 새 정답(상위 100)이 FREEDOM(534개) 이상.
  같은 B 유저의 FREEDOM 단일 수치(V11_ssm_check.log): Recall@20 0.04650, @50 0.08096, @100 0.12095, 비인기 @100 0.0419, 새 정답 @100 534.
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import features  # noqa: E402,F401  (src/·gnoesj_base 경로 설정)
import gpu  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

DEV = "cuda"
EASE_L = [100, 200, 300, 500, 1000]
CEASE_A = [0.3, 1, 3, 10, 30]
ADD_B = [0.1, 0.3, 1.0]
ADD_LT = [10, 100]
L3_G = [30, 100, 300, 1000]
L3_LF = [0.3, 3, 30]


def inv_spd(G):
    L = torch.linalg.cholesky(G)
    P = torch.cholesky_inverse(L)
    del L
    return P


def ease_from_gram(G, lam):
    G = G.clone()
    G.diagonal().add_(lam)
    P = inv_spd(G)
    del G
    B = P / (-P.diagonal())[None, :]
    B.fill_diagonal_(0)
    return B


def l3ae(G, S, lam, gam):
    A = G.clone()
    A.diagonal().add_(lam + gam)
    P = inv_spd(A)
    del A
    M = P @ (G + gam * S)
    B = M - P * (M.diagonal() / P.diagonal())[None, :]
    del M, P
    B.fill_diagonal_(0)
    return B


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    Av = np.sort(np.random.default_rng(5).choice(A, 6000, replace=False))
    pop = np.bincount(tr["item_id"], minlength=N_ITEMS)
    n_users = int(tr["user_id"].max()) + 1
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"].to_numpy(), tr["item_id"].to_numpy())),
                      shape=(max(n_users, users.max() + 1), N_ITEMS))
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    cand = set((u.astype(np.int64) * 100000 + i).tolist())
    G = torch.from_numpy((X.T @ X).toarray()).to(DEV)

    # 속성 행렬 T (상품 × 속성), 속성마다 1/√빈도 가중
    M = load_meta_arrays()
    cols, off = [], 0
    for k in ("store", "leaf", "cat2", "dept"):
        c = np.asarray(M[k])
        cols.append(c + off)
        off += c.max() + 1
    rows = np.tile(np.arange(N_ITEMS), len(cols))
    T = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, np.concatenate(cols))), shape=(N_ITEMS, off))
    T = T @ sp.diags(1 / np.sqrt(np.maximum(np.asarray(T.sum(0)).ravel(), 1))).astype(np.float32)
    TT = torch.from_numpy((T @ T.T).toarray().astype(np.float32)).to(DEV)
    E = torch.from_numpy(np.asarray(gpu.load_st_embeddings(), np.float32)).to(DEV)
    E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-9)
    GF = E @ E.T
    log(f"준비: 학습 {len(tr):,}행, 속성 {off:,}개, 텍스트 임베딩 {tuple(E.shape)} ({time.time() - t0:.0f}s)")

    def top(Bm, us, n=100):
        out = []
        for s in range(0, len(us), 4096):
            xs = torch.from_numpy(X[us[s:s + 4096]].toarray()).to(DEV)
            sc = xs @ Bm
            sc[xs > 0] = -torch.inf
            out.append(torch.topk(sc, n, dim=1).indices.cpu().numpy())
            del xs, sc
        return np.concatenate(out)

    def rec(tp, us, k):
        h = d = 0
        for t, x in zip(tp, us):
            h += len(set(t[:k].tolist()) & gt[x])
            d += min(len(gt[x]), k)
        return h / d

    def evaluate(name, Bm):
        tp = top(Bm, B)
        tail_h = tail_d = n50 = n100 = 0
        for t, x in zip(tp, B):
            g = gt[x]
            gl = {j for j in g if pop[j] <= 50}
            tail_h += len(set(t.tolist()) & gl)
            tail_d += len(gl)
            for r, j in enumerate(t.tolist()):
                if j in g and (x * 100000 + j) not in cand:
                    n100 += 1
                    n50 += r < 50
        row = (rec(tp, B, 20), rec(tp, B, 50), rec(tp, B, 100), tail_h / tail_d, n50, n100)
        log(f"  [B] {name}: Recall@20 {row[0]:.5f}, @50 {row[1]:.5f}, @100 {row[2]:.5f} | 비인기 @100 {row[3]:.4f} | "
            f"후보 밖 새 정답 @50 {n50}, @100 {n100}")
        return row

    def select(family, configs, build):
        best, bc = -1, None
        for c in configs:
            t = time.time()
            Bm = build(*c)
            r = rec(top(Bm, Av, 50), Av, 50)
            log(f"  {family} {c}: A Recall@50 {r:.5f} ({time.time() - t:.0f}s)")
            if r > best:
                best, bc = r, c
            del Bm
            torch.cuda.empty_cache()
        log(f"  → {family} 선택 {bc}")
        return bc

    res = {}
    lam = select("EASE λ", [(x,) for x in EASE_L], lambda la: ease_from_gram(G, la))[0]
    Bm = ease_from_gram(G, lam)
    res["EASE"] = evaluate(f"EASE λ={lam}", Bm)
    del Bm

    c = select("CEASE (λ, α)", [(lam, a) for a in CEASE_A], lambda la, a: ease_from_gram(G + a * a * TT, la))
    Bm = ease_from_gram(G + c[1] ** 2 * TT, c[0])
    res["CEASE"] = evaluate(f"CEASE λ={c[0]} α={c[1]}", Bm)
    del Bm

    B0 = ease_from_gram(G, lam)
    c = select("ADD-EASE (λt, β)", [(lt, b) for lt in ADD_LT for b in ADD_B], lambda lt, b: B0 + b * ease_from_gram(TT, lt))
    Bm = B0 + c[1] * ease_from_gram(TT, c[0])
    res["ADD-EASE"] = evaluate(f"ADD-EASE λ={lam} λt={c[0]} β={c[1]}", Bm)
    del Bm, B0, TT
    torch.cuda.empty_cache()

    S_cache = {}

    def S_of(lf):
        if lf not in S_cache:
            S_cache.clear()
            torch.cuda.empty_cache()
            S_cache[lf] = ease_from_gram(GF, lf)
        return S_cache[lf]

    Bs = S_of(L3_LF[1])
    res["텍스트 S만"] = evaluate(f"텍스트 의미 행렬 S만 (λF={L3_LF[1]})", Bs)
    del Bs
    c = select("L3AE (λF, γ)", [(lf, g) for lf in L3_LF for g in L3_G], lambda lf, g: l3ae(G, S_of(lf), lam, g))
    Bm = l3ae(G, S_of(c[0]), lam, c[1])
    res["L3AE"] = evaluate(f"L3AE λ={lam} λF={c[0]} γ={c[1]}", Bm)
    del Bm

    base = res["EASE"]
    log("== EASE 대비 (B 유저) | 참고 FREEDOM: Recall@20 0.04650, @100 0.12095, 비인기 @100 0.0419, 새 정답 @100 534")
    for k, r in res.items():
        if k == "EASE":
            continue
        ok = r[0] > base[0] and r[2] > base[2] and r[5] >= 534
        log(f"  {k}: Recall@20 {r[0] / base[0] - 1:+.1%}, @50 {r[1] / base[1] - 1:+.1%}, @100 {r[2] / base[2] - 1:+.1%}, "
            f"비인기 @100 {r[3] / base[3] - 1:+.1%}, 새 정답 @100 {r[5] - base[5]:+d} → 통과 기준 {'충족' if ok else '미충족'}")
    log(f"끝 ({time.time() - t0:.0f}s, GPU 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB)")


if __name__ == "__main__":
    main()
