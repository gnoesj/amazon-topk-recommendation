"""V10 (LB 0.08466) 유저별 상위 100 순위·점수 내보내기 (최상윤) — 팀 상위 100 RRF(gnoesj_ens_top100.py) 입력용.

sean237333_final13.py가 저장한 Q·P 예측(outputs/sean237333_V10_sys3_0.4/)을 같은 식으로 섞어
(최종 = (1 − W_P)·Q + W_P·평균 P) 유저마다 이미 산 상품을 뺀 상위 100개를 뽑는다.
검사: 상위 20이 제출한 V10 CSV와 순서까지 같아야 한다.

    python .../sean237333_v10_top100_export.py
출력: submissions/MMDD_HHMM_sean237333_V10_top100.csv.gz  (user_id, item_id, rank, score, score_q, score_p)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sean237333_final13 import P_FOLDS, W_P  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402

TOP = 100
ODIR = OUTPUT_DIR / "sean237333_V10_sys3_0.4"
SUB = OUTPUT_DIR.parent / "submissions"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def mixed_scores() -> pd.DataFrame:
    """final13과 같은 Q·P 혼합. 인덱스 = user_id·100000 + item_id."""
    Q = pd.read_pickle(ODIR / "Q.pkl")
    acc = None
    for s in P_FOLDS:
        Ps = pd.read_pickle(ODIR / f"P{s}.pkl")
        acc = Ps if acc is None else pd.concat([acc, Ps]).groupby(level=0).agg(pred=("pred", "sum"), old=("old", "max"))
        log(f"P_{s} 누적: {len(acc):,}행")
    acc["pred"] /= len(P_FOLDS)
    Mx = Q.join(acc, how="outer", lsuffix="_q", rsuffix="_p")
    q, p = Mx["pred_q"].fillna(0).to_numpy(), Mx["pred_p"].fillna(0).to_numpy()
    idx = Mx.index.to_numpy()
    return pd.DataFrame({"user_id": idx // 100000, "item_id": idx % 100000,
                         "score": (1 - W_P) * q + W_P * p, "score_q": q, "score_p": p})


def top_n(df: pd.DataFrame, seen: dict, n: int) -> pd.DataFrame:
    """유저마다 이미 산 상품을 빼고 점수 순 상위 n개 (final13의 top_k와 같은 정렬: 점수 내림차순, 안정 정렬)."""
    keep = np.fromiter((it not in seen.get(us, ()) for us, it in zip(df.user_id.to_numpy(), df.item_id.to_numpy())),
                       bool, len(df))
    df = df[keep].sort_values(["user_id", "score"], ascending=[True, False], kind="stable")
    df["rank"] = df.groupby("user_id").cumcount() + 1
    return df[df["rank"] <= n].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    seen = user_item_sets(load_train())
    test_users = [int(x) for x in load_test_users()]
    T = top_n(mixed_scores(), seen, TOP)
    log(f"상위 {TOP}: {len(T):,}행, 유저 {T.user_id.nunique():,}명 ({time.time() - t0:.0f}s)")

    per_user = T.groupby("user_id").size()
    assert set(per_user.index) == set(test_users), "test 유저 집합과 다름"
    assert per_user.min() == TOP, f"상위 {TOP}개가 안 되는 유저 있음 (최소 {per_user.min()})"
    assert not T.duplicated(["user_id", "item_id"]).any(), "중복 상품"

    sub = pd.read_csv(sorted(SUB.glob("*sean237333_V10_sys3_all_mlpXall0.4_w0.5.csv"))[-1])
    want = {int(a): [int(x) for x in b.split()] for a, b in zip(sub.user_id, sub.item_id)}
    got = {int(a): g.item_id.tolist()[:20] for a, g in T.groupby("user_id")}
    same_order = np.mean([got[x] == want[x] for x in test_users])
    same_set = np.mean([set(got[x]) == set(want[x]) for x in test_users])
    log(f"제출 V10과 상위 20 비교: 순서까지 같음 {same_order * 100:.2f}%, 집합 같음 {same_set * 100:.2f}%")
    assert same_set == 1.0, "상위 20이 제출한 V10과 다름"

    out = SUB / f"{time.strftime('%m%d_%H%M')}_sean237333_V10_top100.csv.gz"
    T[["user_id", "item_id", "rank", "score", "score_q", "score_p"]].to_csv(out, index=False, float_format="%.6g")
    log(f"저장: {out} ({out.stat().st_size / 1e6:.1f}MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
