"""분할 방식 진단: 리더보드 정답이 '유저별 랜덤 10%'인지 '유저별 최근 10%'인지 판별합니다.

두 분할 방식에서 순위가 뒤집히는 모델 쌍을 비교합니다.
- itemknn      : 유저의 전체 구매 이력으로 비슷한 아이템 추천 → 랜덤 분할에서 강함
- pop_time_90d : 유저의 마지막 구매 시점 ±45일에 많이 팔린 아이템 → 최근 분할에서 강함
- pop_all      : 전체 인기순 (기준점)

    python scripts/sean237333_probe_split.py              # 로컬 비교표 + 진단용 제출 파일 3개 생성
    python scripts/sean237333_probe_split.py --no-submit

판정: LB에서 itemknn이 pop_time_90d보다 훨씬 높으면 랜덤 분할, 비슷하거나 낮으면 최근 분할.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS  # noqa: E402
from src.data import load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402

DAY_MS = 86_400_000


def pop_all(train_df):
    pop = np.bincount(train_df["item_id"], minlength=N_ITEMS).astype(np.float32)
    return lambda users: np.broadcast_to(pop, (len(users), N_ITEMS))


def pop_time(train_df, window_days: float = 90):
    """유저의 마지막 상호작용 시점 ±window/2 동안의 아이템 판매량. 동점은 전체 인기순으로 정렬."""
    order = np.argsort(train_df["timestamp"].to_numpy(), kind="mergesort")
    ts = train_df["timestamp"].to_numpy()[order]
    items = train_df["item_id"].to_numpy()[order]
    last = train_df.groupby("user_id")["timestamp"].max()
    tiebreak = np.bincount(train_df["item_id"], minlength=N_ITEMS).astype(np.float32)
    tiebreak /= tiebreak.max() * 1000
    half = window_days * DAY_MS / 2
    cache = {}

    def window_counts(t):
        day = int(t // DAY_MS)
        if day not in cache:
            lo, hi = np.searchsorted(ts, [t - half, t + half])
            cache[day] = np.bincount(items[lo:hi], minlength=N_ITEMS).astype(np.float32) + tiebreak
        return cache[day]

    return lambda users: np.stack([window_counts(last.loc[u]) for u in users])


def itemknn(train_df, alpha: float = 0.5):
    """코사인 계열 아이템 유사도 C_ij / (deg_i^alpha * deg_j^(1-alpha)), 대각 0. 희소 행렬로 계산합니다."""
    X = to_csr(train_df)
    C = (X.T @ X).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    deg = np.asarray(X.sum(axis=0)).ravel() + 1e-6
    S = (sp.diags(deg ** -alpha) @ C @ sp.diags(deg ** -(1 - alpha))).astype(np.float32).tocsr()
    return lambda users: (X[users] @ S).toarray()


MODELS = {"pop_all": pop_all, "pop_time_90d": pop_time, "itemknn": itemknn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-submit", action="store_true")
    args = ap.parse_args()

    train = load_train()

    # 1) 두 분할 방식에서 로컬 점수 비교
    table = {}
    for mode in MODES:
        tr, va = split_per_user(train, mode=mode)
        gt = gt_from_df(va)
        users = np.fromiter(gt.keys(), dtype=np.int32)
        seen = to_csr(tr)
        table[mode] = {name: recall_at_k(topk_batched(make(tr), users, seen), gt) for name, make in MODELS.items()}

    print(f"{'model':<14}" + "".join(f"{m:>12}" for m in MODES))
    for name in MODELS:
        print(f"{name:<14}" + "".join(f"{table[m][name]:>12.5f}" for m in MODES))
    for mode in MODES:
        ratio = table[mode]["itemknn"] / table[mode]["pop_time_90d"]
        print(f"[{mode}] itemknn / pop_time_90d = {ratio:.2f}")

    # 2) 전체 train으로 진단용 제출 파일 생성
    if not args.no_submit:
        test_users = load_test_users()
        seen_sets = user_item_sets(train)
        full_seen = to_csr(train)
        for name, make in MODELS.items():
            recs = topk_batched(make(train), test_users, full_seen)
            save_submission(recs, test_users, f"probe_{name}", seen=seen_sets)


if __name__ == "__main__":
    main()
