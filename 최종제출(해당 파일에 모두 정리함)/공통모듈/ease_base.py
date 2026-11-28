"""EASE (Embarrassingly Shallow AutoEncoder, Steck 2019) — 담당: gnoesj (최재성)

강의 연결 (L14 Weight Learning Model in CF):
    L14는 item-item CF의 가중치 w_ij를 '임의의 유사도' 대신 SSE를 최소화하도록 학습했다.
    EASE는 같은 아이디어를 implicit(0/1) 행렬 전체에 적용하고, 정규화(L15)를 넣어 닫힌 해로 푼다.

        min_B ||X - XB||_F^2 + λ||B||_F^2   s.t. diag(B) = 0
        P = (XᵀX + λI)^-1,   B_ij = -P_ij / P_jj  (i≠j),  B_jj = 0
        score(u, ·) = X_u · B

    python "최종제출(해당 파일에 모두 정리함)/공통모듈/ease_base.py"                         # λ 탐색(random) → 최적 λ로 제출 파일 생성
    python "최종제출(해당 파일에 모두 정리함)/공통모듈/ease_base.py" --modes random temporal --no-submit
    python "최종제출(해당 파일에 모두 정리함)/공통모듈/ease_base.py" --lams 500 --no-submit
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)

from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def fit_ease(X, lam: float) -> np.ndarray:
    """X: (users x items) csr, 0/1. 반환: B (items x items) float32, 대각 0."""
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    del G
    B = P / (-np.diag(P))  # 열 j를 -P_jj로 나눔
    B[np.diag_indices_from(B)] = 0.0
    return B.astype(np.float32)


def make_score_fn(train_df, lam: float):
    X = to_csr(train_df)
    B = fit_ease(X, lam)
    return lambda users: X[users] @ B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[200, 500, 1000, 2000])
    ap.add_argument("--modes", nargs="+", default=["random"], choices=["random", "temporal"])
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()

    train = load_train()

    # 1) 로컬 검증: 분할 방식 x λ
    results = {}
    for mode in args.modes:
        tr, va = split_per_user(train, mode=mode)
        gt = gt_from_df(va)
        users = np.fromiter(gt.keys(), dtype=np.int32)
        seen = to_csr(tr)
        for lam in args.lams:
            t = time.time()
            recs = topk_batched(make_score_fn(tr, lam), users, seen)
            r = recall_at_k(recs, gt)
            results[(mode, lam)] = r
            print(f"[{mode:>8}] λ={lam:>7g}  Recall@20 = {r:.5f}  ({time.time() - t:.0f}s)", flush=True)

    print("\n요약")
    for (mode, lam), r in results.items():
        print(f"  {mode:>8}  λ={lam:>7g}  {r:.5f}")

    # 2) 최적 λ(첫 번째 mode 기준)로 전체 train 재학습 → 제출 파일
    if not args.no_submit:
        mode0 = args.modes[0]
        best = max(args.lams, key=lambda l: results[(mode0, l)])
        print(f"\n전체 train으로 재학습: λ={best:g} ({mode0} 기준 최적)")
        test_users = load_test_users()
        recs = topk_batched(make_score_fn(train, best), test_users, to_csr(train))
        save_submission(recs, test_users, f"gnoesj_ease_l{best:g}", seen=user_item_sets(train))


if __name__ == "__main__":
    main()
