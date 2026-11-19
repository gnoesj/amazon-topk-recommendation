"""[V10 준비] FREEDOM 학습 에폭 정하기 + 단일 모델 성능 확인 (fold 42) — 담당: kwonyeonghun (권영훈)

학습 = fold 42의 보이는 이력(tr). 에폭은 A 유저(랭커 학습 쪽)의 숨긴 정답(va)으로 Recall@50을 10 에폭마다 재서 고름 (5번 연속 개선 없으면 중단).
평가 유저(B)는 고른 뒤 단일 모델 Recall@20·@50을 재는 데만 씀. 기준: EASE λ=200 (파이프라인 설정).
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import features  # noqa: E402,F401  (src/·gnoesj_base 경로 설정)
import gpu  # noqa: E402
from ease import fit_ease  # noqa: E402
from freedom import FreedomModel, item_graph  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402

from src.config import SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402


def recall(score_fn, users, gt, ks=(20, 50)):
    h, d = {k: 0 for k in ks}, {k: 0 for k in ks}
    for s in range(0, len(users), 4096):
        ub = users[s:s + 4096]
        top = torch.topk(score_fn(ub), max(ks), dim=1).indices.cpu().numpy()
        for t, x in zip(top, ub):
            for k in ks:
                h[k] += len(set(t[:k].tolist()) & gt[x])
                d[k] += min(len(gt[x]), k)
    return {k: h[k] / d[k] for k in ks}


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    Av = np.sort(np.random.default_rng(5).choice(A, 6000, replace=False))  # 에폭 고르기용 A 유저 일부 (속도)
    G = item_graph(load_meta_arrays(), gpu.load_st_embeddings())
    log(f"고정 상품 그래프: 간선 {G._nnz():,} ({time.time() - t0:.0f}s)")
    fm = FreedomModel(tr, gpu.load_st_embeddings(), G)
    best, best_ep, best_state, bad = -1, 0, None, 0
    while fm.ep < 400:
        t = time.time()
        fm.train_epochs(10)
        r = recall(lambda ub: fm.scores(ub), Av, gt, (50,))[50]
        log(f"  에폭 {fm.ep}: A 유저 Recall@50 {r:.5f} ({time.time() - t:.0f}s)")
        if r > best + 1e-5:
            best, best_ep, bad = r, fm.ep, 0
            best_state = copy.deepcopy(fm.m.state_dict())
        else:
            bad += 1
            if bad >= 5:
                break
    fm.m.load_state_dict(best_state)
    log(f"고른 에폭: {best_ep} (A 유저 Recall@50 {best:.5f})")
    U, I = fm.embeddings()
    rf = recall(lambda ub: fm.scores(ub, U, I), B, gt)
    Bm = torch.from_numpy(fit_ease(fm.X, 200)).to("cuda")
    Xt = fm.X

    def ease(ub):
        S = torch.from_numpy(Xt[ub].toarray()).to("cuda") @ Bm
        S[torch.from_numpy(Xt[ub].toarray()).to("cuda") > 0] = -torch.inf
        return S
    re = recall(ease, B, gt)
    log(f"== B 유저 단일 모델: FREEDOM Recall@20 {rf[20]:.5f}, @50 {rf[50]:.5f} | EASE λ=200 @20 {re[20]:.5f}, @50 {re[50]:.5f}")
    log(f"GPU 최대 메모리 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB, 끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
