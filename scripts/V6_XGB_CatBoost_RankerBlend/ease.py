"""EASE (Embarrassingly Shallow Autoencoder; Steck, WWW 2019).

아이템-아이템 가중치 행렬 B를 수식 한 번으로 구하는 선형 모델입니다. 학습 반복이 없어 결과가 항상 같습니다.

    min_B ||X - XB||² + λ||B||²   (단, B의 대각선 = 0)
    →  P = (XᵀX + λI)⁻¹,   B_ij = -P_ij / P_jj  (i ≠ j)
    추천 점수 = X[u] @ B   (유저가 본 아이템들이 각 후보 아이템에 주는 가중치의 합)

    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ease.py                  # 로컬 검증 + 제출 파일 생성
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ease.py --no-submit      # 로컬 점수만
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ease.py --lam 500 1000   # 여러 λ를 비교하고 가장 좋은 값으로 제출 파일 생성
    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ease.py --save-scores    # 앙상블용 후보(유저별 상위 200개 + 점수)를 outputs/에 저장

GPU(CUDA)가 있으면 역행렬을 GPU로 계산합니다 (gpu.py). 없으면 CPU로 자동 전환합니다 (메모리 약 4GB, 학습 1회 약 25초).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import lapack

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 이 폴더 (gpu.py)

from src.config import OUTPUT_DIR, K  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

from gpu import cuda_ok, device_name, fit_ease_gpu  # noqa: E402

DEFAULT_LAM = 300.0  # 로컬 검증으로 고른 값. 200~500 구간은 거의 같음 (EXPERIMENTS.md 참고)
NAME = "kwonyeonghun_ease"


def fit_ease(X, lam: float) -> np.ndarray:
    """유저×아이템 희소 행렬 X → 아이템×아이템 가중치 행렬 B (대각선 0). GPU가 있으면 GPU로 계산."""
    if cuda_ok():
        try:
            return fit_ease_gpu(X, lam)
        except RuntimeError as e:  # GPU 메모리 부족 등
            print(f"[gpu] EASE GPU 계산 실패 → CPU로 계산합니다 ({str(e)[:80]})", flush=True)
    return fit_ease_cpu(X, lam)


def fit_ease_cpu(X, lam: float) -> np.ndarray:
    """CPU 구현 (LAPACK 촐레스키 분해)."""
    G = (X.T @ X).toarray(order="F").astype(np.float32, copy=False)
    G[np.diag_indices_from(G)] += lam
    # G + λI는 대칭 양의 정부호 → 촐레스키 분해로 역행렬 (일반 역행렬보다 약 2배 빠름)
    c, info = lapack.spotrf(G, lower=0, overwrite_a=1)
    if info != 0:
        raise RuntimeError(f"촐레스키 분해 실패 (info={info}). lam을 키워 보세요.")
    P, info = lapack.spotri(c, lower=0, overwrite_c=1)
    if info != 0:
        raise RuntimeError(f"역행렬 계산 실패 (info={info}).")
    n = len(P)
    for s in range(0, n, 2048):  # spotri는 위쪽 삼각형만 채움 → 아래쪽을 제자리에서 복사
        e = min(s + 2048, n)
        P[s:e, :s] = P[:s, s:e].T
        blk = P[s:e, s:e]
        iu = np.triu_indices(e - s, 1)
        blk.T[iu] = blk[iu]
    # P가 대칭이므로 행 단위로 나누면 Bᵀ가 되고, 전치하면 복사 없이 B를 얻음
    P /= -np.diag(P).copy()[:, None]
    P[np.diag_indices_from(P)] = 0
    return P.T


def topn_with_scores(score_fn, users, seen, n: int, batch: int = 1024):
    """유저별 상위 n개 아이템과 점수 (이미 본 아이템 제외, 점수 내림차순)."""
    users = np.asarray(users)
    items = np.empty((len(users), n), dtype=np.int32)
    scores = np.empty((len(users), n), dtype=np.float32)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = np.asarray(score_fn(ub), dtype=np.float32)
        rows = seen[ub]
        S[np.repeat(np.arange(len(ub)), np.diff(rows.indptr)), rows.indices] = -np.inf
        idx = np.argpartition(-S, n, axis=1)[:, :n]
        part = np.take_along_axis(S, idx, axis=1)
        order = np.argsort(-part, axis=1)
        items[s:s + len(ub)] = np.take_along_axis(idx, order, axis=1)
        scores[s:s + len(ub)] = np.take_along_axis(part, order, axis=1)
    return items, scores


def recommend(train_df, users, lam: float, n: int):
    X = to_csr(train_df)
    B = fit_ease(X, lam)
    return topn_with_scores(lambda ub: X[ub] @ B, users, X, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, nargs="+", default=[DEFAULT_LAM], help="L2 정규화 세기 (여러 개면 비교)")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--save-scores", action="store_true", help="앙상블용 후보를 outputs/에 저장")
    ap.add_argument("--topn", type=int, default=200, help="--save-scores로 저장할 유저당 후보 수")
    args = ap.parse_args()
    n = max(K, args.topn) if args.save_scores else K

    train = load_train()
    print(f"[device] EASE 역행렬 계산: {device_name()}", flush=True)

    # 1) 로컬 검증
    tr, va = split_per_user(train)
    gt = gt_from_df(va)
    val_users = np.fromiter(gt.keys(), dtype=np.int32)
    best = None
    for lam in args.lam:
        t0 = time.time()
        items, scores = recommend(tr, val_users, lam, n)
        r = recall_at_k(dict(zip(val_users.tolist(), items[:, :K].tolist())), gt)
        print(f"[local] lam={lam:g}  Recall@20 = {r:.5f}  ({time.time() - t0:.0f}s)")
        if best is None or r > best[0]:
            best = (r, lam, items, scores)
    _, lam, items, scores = best
    if len(args.lam) > 1:
        print(f"[local] 가장 좋은 lam = {lam:g}")
    if args.save_scores:
        OUTPUT_DIR.mkdir(exist_ok=True)
        np.savez_compressed(OUTPUT_DIR / f"{NAME}_val.npz", users=val_users, items=items, scores=scores, lam=lam)
    del best, items, scores

    # 2) 전체 train으로 다시 학습해서 제출 파일 생성
    if not args.no_submit:
        test_users = load_test_users()
        items, scores = recommend(train, test_users, lam, n)
        recs = dict(zip(test_users.tolist(), items[:, :K].tolist()))
        save_submission(recs, test_users, f"ease_lam{lam:g}", seen=user_item_sets(train))
        if args.save_scores:
            np.savez_compressed(OUTPUT_DIR / f"{NAME}_test.npz", users=test_users, items=items, scores=scores, lam=lam)


if __name__ == "__main__":
    main()
