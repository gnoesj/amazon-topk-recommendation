"""[V13 사전 측정] V12 후보 밖에 정밀도 높은 후보를 주는 점수 모델이 남아 있는가 — 담당: kwonyeonghun (권영훈)

V12의 리더보드 상승(+1.29%)은 '기존 후보보다 정답 비율이 높은 새 후보 + 그 점수 특징'에서 나왔다(L3AE-Qwen 상위 100, 기존 대비 1.43배).
같은 원리를 이어가려면 V12 후보(유저당 약 666개) 밖에서 기존 후보보다 정밀도가 높은 상품을 주는 점수 모델이 있어야 한다.
fold 42 B 유저(18,022명)에서 점수 모델별 상위 20·50·100 중 V12 후보 밖 상품의 수·정답 수·정밀도(V12 후보 정밀도 대비)를 잰다.
  FREEDOM (V10 fold 임베딩), FREEDOM-R (리뷰 그래프 1/3, VX_FreedomReviewGraph와 같은 설정, 90 에폭),
  Qwen 텍스트만 S (λF=3), L3AE-Qwen (V12 출처 자체: 상위 100은 이미 후보 → 101~200위가 남은 몫)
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
from freedom import FreedomModel, item_graph  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402
from qwen_emb import load_qwen_embeddings  # noqa: E402
from review_graph import review_embeddings, review_graph  # noqa: E402
from sideease_check import ease_from_gram, l3ae  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
    z = np.load(OUTPUT_DIR / "V12_local" / "pred12.npz")
    cu, ci = z["u"], z["i"]
    cand = set((cu.astype(np.int64) * 100000 + ci).tolist())
    ngt = sum(len(gt[x]) for x in B)
    in_c = sum(1 for x in B for j in gt[x] if (x * 100000 + j) in cand)
    base = in_c / len(cu)
    log(f"V12 후보: 유저당 {len(cu) / len(B):.0f}개, 후보 안 정답 {in_c:,}/{ngt:,} ({in_c / ngt:.1%}), 정밀도 {base:.4%}")

    def measure(name, score_fn, depth=100, skip=0):
        tops = []
        for s in range(0, len(B), 2048):
            ub = B[s:s + 2048]
            S = score_fn(ub)
            S[torch.from_numpy(X[ub].toarray()).cuda() > 0] = -torch.inf
            tops.append(torch.topk(S, skip + depth, dim=1).indices[:, skip:].cpu().numpy())
            del S
        tp = np.concatenate(tops)
        for N in (20, 50, 100):
            if N > depth:
                continue
            new = hit = 0
            for t, x in zip(tp, B):
                for j in t[:N].tolist():
                    if (x * 100000 + j) not in cand:
                        new += 1
                        hit += j in gt[x]
            rng = f"{skip + 1}~{skip + N}위" if skip else f"상위 {N}"
            log(f"  {name} {rng}: V12 후보 밖 유저당 {new / len(B):.1f}개, 정답 {hit}, 정밀도 {hit / max(new, 1):.4%} "
                f"(V12 후보의 {hit / max(new, 1) / base:.2f}배), 후보 상한 +{hit / ngt:.2%}")
        torch.cuda.empty_cache()

    Xg = lambda ub: torch.from_numpy(X[ub].toarray()).cuda()  # noqa: E731

    # FREEDOM (V10 fold 42 임베딩)
    e = np.load(OUTPUT_DIR / "V10_freedom" / "emb_o42.npz")
    U, I = torch.from_numpy(e["U"].astype(np.float32)).cuda(), torch.from_numpy(e["I"].astype(np.float32)).cuda()
    measure("FREEDOM", lambda ub: U[torch.from_numpy(ub.astype(np.int64)).cuda()] @ I.T)
    del U, I

    # Qwen 텍스트만 S, L3AE-Qwen 101~200위
    E = torch.from_numpy(load_qwen_embeddings("4B")).cuda()
    E = E / E.norm(dim=1, keepdim=True)
    S_q = ease_from_gram(E @ E.T, 3)
    del E
    measure("Qwen 텍스트만", lambda ub: Xg(ub) @ S_q)
    G = torch.from_numpy((X.T @ X).toarray()).cuda()
    Bm = l3ae(G, S_q, 500, 300)
    del G, S_q
    measure("L3AE-Qwen", lambda ub: Xg(ub) @ Bm, skip=100)
    del Bm
    torch.cuda.empty_cache()

    # FREEDOM-R (리뷰 그래프 1/3, 90 에폭)
    t = time.time()
    E_st = gpu.load_st_embeddings()
    Gm = item_graph(load_meta_arrays(), E_st)
    Gr = ((2 / 3) * Gm + (1 / 3) * review_graph(tr, review_embeddings())).coalesce()
    fm = FreedomModel(tr, E_st, Gr)
    fm.train_epochs(90)
    U, I = fm.embeddings()
    log(f"FREEDOM-R 학습 ({time.time() - t:.0f}s)")
    measure("FREEDOM-R", lambda ub: (U[torch.from_numpy(ub.astype(np.int64)).cuda()] @ I.T).detach())
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
