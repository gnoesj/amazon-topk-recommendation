"""EASE + RP3beta 점수 블렌딩 — 담당: gnoesj (최재성)

강의 연결 (L13 Hybrid Methods, L15 BellKor "Blending the solutions leads to the best"):
    두 추천기의 점수를 유저별로 정규화한 뒤 선형 결합한다.

        score = (1 - w) · norm(EASE) + w · norm(RP3beta),   norm(s) = s / max_i |s_i| (유저별)

    python scripts/gnoesj_blend.py                                  # w 탐색(random) → 최적 w로 제출 파일
    python scripts/gnoesj_blend.py --modes random temporal --no-submit
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnoesj_ease import fit_ease  # noqa: E402
from gnoesj_rp3b import RP3b  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402


def _norm(S):
    return S / (np.abs(S).max(axis=1, keepdims=True) + 1e-12)


def blend_topk(train_df, users, ws, lam, alpha, beta, k=K, batch=1024):
    """ws 각각에 대한 {w: {user: top-k}} 를 한 번의 점수 계산으로 만든다."""
    X = to_csr(train_df)
    B = fit_ease(X, lam)
    W = RP3b(X).weights(alpha, beta)
    out = {w: {} for w in ws}
    users = np.asarray(users)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        Xb = X[ub]
        S1, S2 = _norm(Xb @ B), _norm((Xb @ W).toarray())
        r, c = np.repeat(np.arange(len(ub)), np.diff(Xb.indptr)), Xb.indices
        for w in ws:
            S = (1 - w) * S1 + w * S2
            S[r, c] = -np.inf
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            top = np.take_along_axis(idx, np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1), axis=1)
            out[w].update(zip(ub.tolist(), top.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", type=float, nargs="+", default=[0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
    ap.add_argument("--lam", type=float, default=200)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--modes", nargs="+", default=["random"], choices=["random", "temporal"])
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()
    print(f"EASE λ={args.lam:g}, RP3beta α={args.alpha:g} β={args.beta:g}", flush=True)

    train = load_train()
    results = {}
    for mode in args.modes:
        t = time.time()
        tr, va = split_per_user(train, mode=mode)
        gt = gt_from_df(va)
        recs = blend_topk(tr, np.fromiter(gt.keys(), dtype=np.int32), args.ws, args.lam, args.alpha, args.beta)
        for w in args.ws:
            results[(mode, w)] = recall_at_k(recs[w], gt)
            print(f"[{mode:>8}] w(RP3b)={w:<4g} Recall@20 = {results[(mode, w)]:.5f}", flush=True)
        print(f"  ({time.time() - t:.0f}s)")

    if not args.no_submit:
        mode0 = args.modes[0]
        best = max(args.ws, key=lambda w: results[(mode0, w)])
        print(f"\n전체 train으로 재학습: w={best:g} ({mode0} 기준 최적)")
        test_users = load_test_users()
        recs = blend_topk(train, test_users, [best], args.lam, args.alpha, args.beta)[best]
        name = f"gnoesj_blend_ease{args.lam:g}_rp3b{args.alpha:g}-{args.beta:g}_w{best:g}"
        save_submission(recs, test_users, name, seen=user_item_sets(train))


if __name__ == "__main__":
    main()
