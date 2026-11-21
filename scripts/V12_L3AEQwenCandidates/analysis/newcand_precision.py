"""[V12 사전 측정] L3AE-Qwen4B 상위 N 중 V10 후보 밖 상품의 정답 비율 (후보 출처로 쓸 가치) — 담당: kwonyeonghun (권영훈)

예전에 실패한 후보 추가(VX_AgreementCandidates: 협업 출처의 깊은 순위)는 정밀도가 기존 후보의 0.3~0.7배였다.
L3AE-Qwen4B(λ=500, λF=3, γ=300; sideease_check.py·emb_check.py에서 A 유저로 고른 값)의 상위 20·50·100에서
기존 V10 후보(유저당 약 647개)에 없는 상품이 유저당 몇 개이고, 그 안 정답 비율이 기존 후보 대비 몇 배인지 잰다 (fold 42 B 유저).
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features  # noqa: E402,F401
from qwen_emb import load_qwen_embeddings  # noqa: E402
from sideease_check import ease_from_gram, l3ae  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402


def main():
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    cand = set((u.astype(np.int64) * 100000 + i).tolist())
    G = torch.from_numpy((X.T @ X).toarray()).cuda()
    E = torch.from_numpy(load_qwen_embeddings("4B")).cuda()
    E = E / E.norm(dim=1, keepdim=True)
    S = ease_from_gram(E @ E.T, 3)
    del E
    Bm = l3ae(G, S, 500, 300)
    del S, G
    tops = []
    for s in range(0, len(B), 4096):
        xs = torch.from_numpy(X[B[s:s + 4096]].toarray()).cuda()
        sc = xs @ Bm
        sc[xs > 0] = -torch.inf
        tops.append(torch.topk(sc, 100, dim=1).indices.cpu().numpy())
    tp = np.concatenate(tops)
    ngt = sum(len(gt[x]) for x in B)
    in_c = sum(1 for x in B for j in gt[x] if (x * 100000 + j) in cand)
    base = in_c / len(u)
    print(f"B 유저 {len(B):,}명, 정답 {ngt:,}, V10 후보 안 정답 {in_c:,} ({in_c / ngt:.1%}), 기존 후보 정밀도 {base:.4%}")
    for N in (20, 50, 100):
        new = hit = 0
        for t, x in zip(tp, B):
            for j in t[:N].tolist():
                if (x * 100000 + j) not in cand:
                    new += 1
                    hit += j in gt[x]
        print(f"L3AE-Qwen4B 상위 {N}: 새 후보 유저당 {new / len(B):.1f}개, 새 정답 {hit}, 정밀도 {hit / new:.4%} "
              f"(기존의 {hit / new / base:.2f}배), 후보 상한 +{hit / ngt:.2%}")


if __name__ == "__main__":
    main()
