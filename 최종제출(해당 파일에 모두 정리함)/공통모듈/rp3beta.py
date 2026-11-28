"""RP3beta (Paudel et al. 2017) — 담당: gnoesj (최재성)

강의 연결 (L11 Random Walk with Restart, Item Recommendation):
    유저-아이템 이분 그래프에서 유저를 seed로 랜덤 워크한 뒤, 도착 확률이 높은 아이템을 추천한다.
    RP3beta는 user → item → user → item 3-step 랜덤 워크 확률에
      - α: 전이확률을 α제곱 (α<1이면 차수가 높은 노드를 덜 깎음, α>1이면 더 깎음)
      - β: 도착 아이템의 인기도^β로 나눔 (L11 "high-degree 노드를 거치는 경로에 패널티")
    를 넣은 것이다.

        W_ij = deg_i^-α · Σ_u X_ui X_uj deg_u^-α  /  deg_j^β      (대각 0)
        score(u, ·) = X_u · W

    python "최종제출(해당 파일에 모두 정리함)/공통모듈/rp3beta.py"                          # (α, β) 탐색(random) → 최적값으로 제출 파일 생성
    python "최종제출(해당 파일에 모두 정리함)/공통모듈/rp3beta.py" --modes random temporal --no-submit
"""
import argparse
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)

from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


class RP3b:
    """α마다 공통 행렬 M(α) = Xᵀ diag(deg_u^-α) X 를 한 번만 계산하고 β는 열 스케일로 바꾼다."""

    def __init__(self, X: sp.csr_matrix):
        self.X = X
        self.deg_u = np.asarray(X.sum(axis=1)).ravel() + 1e-9
        self.deg_i = np.asarray(X.sum(axis=0)).ravel() + 1e-9
        self._alpha, self._M = None, None

    def weights(self, alpha: float, beta: float) -> sp.csr_matrix:
        if self._alpha != alpha:
            M = (self.X.T @ sp.diags(self.deg_u ** -alpha) @ self.X).tocsr()
            M.setdiag(0)
            M.eliminate_zeros()
            self._alpha, self._M = alpha, M.astype(np.float32)
        return (sp.diags(self.deg_i ** -alpha) @ self._M @ sp.diags(self.deg_i ** -beta)).astype(np.float32).tocsr()

    def score_fn(self, alpha: float, beta: float):
        W = self.weights(alpha, beta)
        return lambda users: (self.X[users] @ W).toarray()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.8, 1.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.2, 0.35, 0.5])
    ap.add_argument("--modes", nargs="+", default=["random"], choices=["random", "temporal"])
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()

    train = load_train()
    grid = list(product(args.alphas, args.betas))

    # 1) 로컬 검증: 분할 방식 x (α, β)
    results = {}
    for mode in args.modes:
        tr, va = split_per_user(train, mode=mode)
        gt = gt_from_df(va)
        users = np.fromiter(gt.keys(), dtype=np.int32)
        seen = to_csr(tr)
        model = RP3b(to_csr(tr))
        for a, b in grid:
            t = time.time()
            r = recall_at_k(topk_batched(model.score_fn(a, b), users, seen), gt)
            results[(mode, a, b)] = r
            print(f"[{mode:>8}] α={a:<4g} β={b:<5g} Recall@20 = {r:.5f}  ({time.time() - t:.0f}s)", flush=True)

    print("\n요약 (mode별 상위 5개)")
    for mode in args.modes:
        top = sorted(((r, a, b) for (m, a, b), r in results.items() if m == mode), reverse=True)[:5]
        for r, a, b in top:
            print(f"  {mode:>8}  α={a:<4g} β={b:<5g} {r:.5f}")

    # 2) 최적 (α, β)(첫 번째 mode 기준)로 전체 train 재학습 → 제출 파일
    if not args.no_submit:
        mode0 = args.modes[0]
        a, b = max(grid, key=lambda ab: results[(mode0, *ab)])
        print(f"\n전체 train으로 재학습: α={a:g}, β={b:g} ({mode0} 기준 최적)")
        test_users = load_test_users()
        recs = topk_batched(RP3b(to_csr(train)).score_fn(a, b), test_users, to_csr(train))
        save_submission(recs, test_users, f"gnoesj_rp3b_a{a:g}_b{b:g}", seen=user_item_sets(train))


if __name__ == "__main__":
    main()
