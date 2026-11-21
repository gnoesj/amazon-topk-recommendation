"""[V12 후보] 텍스트 임베딩 모델 크기만 바꾸면 추천 신호가 강해지는가 — bge-small vs Qwen3-Embedding 0.6B·4B — 담당: kwonyeonghun (권영훈)

근거: AlphaRec(ICLR 2025) — 언어 모델이 클수록 상품 표현의 협업 신호가 강해짐.
같은 상품 텍스트, 같은 모델 구조에서 임베딩만 바꿔 fold 42에서 비교 (sideease_check.py와 같은 나눔·지표):
  텍스트만: S = EASE(FFᵀ, λF), 점수 = X[u] @ S          (텍스트 표현 자체의 추천력)
  L3AE    : 구매 EASE + γ·텍스트 S 정규화 (λ = 500)     (구매 기록과 합쳤을 때)
하이퍼파라미터(λF, γ)는 임베딩마다 A 유저 표본 6,000명의 Recall@50으로 고르고, 평가는 B 유저 18,022명.
판정(미리 정함): Qwen이 bge-small보다 '텍스트만' Recall@20을 20% 이상 올리거나 L3AE Recall@20을 5% 이상 올리면
  → 새 임베딩으로 L3AE·FREEDOM 특징을 만들어 fold 3개 확인 실험(+0.6% 이상)으로 넘김.
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features  # noqa: E402,F401
import gpu  # noqa: E402
from gnoesj_features import log  # noqa: E402
from qwen_emb import load_qwen_embeddings  # noqa: E402
from sideease_check import ease_from_gram, l3ae  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

DEV = "cuda"
LAM = 500
LF = [0.1, 0.3, 1, 3, 10]
GAM = [100, 300, 1000]


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    Av = np.sort(np.random.default_rng(5).choice(A, 6000, replace=False))
    pop = np.bincount(tr["item_id"], minlength=N_ITEMS)
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"].to_numpy(), tr["item_id"].to_numpy())),
                      shape=(36043, N_ITEMS))
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    cand = set((u.astype(np.int64) * 100000 + i).tolist())
    G = torch.from_numpy((X.T @ X).toarray()).to(DEV)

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
        tail_h = tail_d = n100 = 0
        for t, x in zip(tp, B):
            g = gt[x]
            gl = {j for j in g if pop[j] <= 50}
            tail_h += len(set(t.tolist()) & gl)
            tail_d += len(gl)
            n100 += sum(1 for j in t.tolist() if j in g and (x * 100000 + j) not in cand)
        row = (rec(tp, B, 20), rec(tp, B, 50), rec(tp, B, 100), tail_h / tail_d, n100)
        log(f"  [B] {name}: Recall@20 {row[0]:.5f}, @50 {row[1]:.5f}, @100 {row[2]:.5f} | 비인기 @100 {row[3]:.4f} | "
            f"후보 밖 새 정답 @100 {n100}")
        return row

    embs = {"bge-small": lambda: gpu.load_st_embeddings(), "Qwen3-0.6B": lambda: load_qwen_embeddings("0.6B"),
            "Qwen3-4B": lambda: load_qwen_embeddings("4B")}
    res = {}
    for name, load in embs.items():
        E = torch.from_numpy(np.asarray(load(), np.float32)).to(DEV)
        E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-9)
        GF = E @ E.T
        del E
        log(f"== {name}")
        best, blf = -1, None
        for lf in LF:
            S = ease_from_gram(GF, lf)
            r = rec(top(S, Av, 50), Av, 50)
            log(f"  텍스트만 λF={lf}: A Recall@50 {r:.5f}")
            if r > best:
                best, blf = r, lf
            del S
        S = ease_from_gram(GF, blf)
        res[(name, "텍스트만")] = evaluate(f"{name} 텍스트만 λF={blf}", S)
        del S
        best, bc = -1, None
        for lf in LF:
            S = ease_from_gram(GF, lf)
            for g in GAM:
                Bm = l3ae(G, S, LAM, g)
                r = rec(top(Bm, Av, 50), Av, 50)
                if r > best:
                    best, bc = r, (lf, g)
                del Bm
            del S
            torch.cuda.empty_cache()
        S = ease_from_gram(GF, bc[0])
        Bm = l3ae(G, S, LAM, bc[1])
        res[(name, "L3AE")] = evaluate(f"{name} L3AE λF={bc[0]} γ={bc[1]}", Bm)
        del S, Bm, GF
        torch.cuda.empty_cache()
    log("== bge-small 대비 (B 유저)")
    for kind in ("텍스트만", "L3AE"):
        b = res[("bge-small", kind)]
        for name in ("Qwen3-0.6B", "Qwen3-4B"):
            r = res[(name, kind)]
            log(f"  {kind} {name}: Recall@20 {r[0] / b[0] - 1:+.1%}, @50 {r[1] / b[1] - 1:+.1%}, @100 {r[2] / b[2] - 1:+.1%}, "
                f"비인기 @100 {r[3] / b[3] - 1:+.1%}, 새 정답 @100 {r[4] - b[4]:+d}")
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
