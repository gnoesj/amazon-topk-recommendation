"""[V12 팀 앙상블, 11/26] V12 최종 점수 + w × 박준영 v3 재실행 점수의 확률 평균 — 담당: kwonyeonghun (권영훈)

입력: 박준영 님(zobbo0408)이 v3 캐시를 다시 불러 내보낸 유저별 상위 100
  (origin/zobbo0408 `scripts/zobbo0408_v3_top100_export.py`, 커밋 7ef5450 → `1125_2324_zobbo0408_v3_top100.npz`:
   user_id, item_id, rank, final_score = 0.95·Q + 0.05·P, 유저별 순위순 100행)
  리더보드 0.08490을 받은 v3 제출 목록과는 상위 20이 유저당 약 2.2개 다르다 (특징 모델을 다시 학습한 실행).
두 점수 모두 보정된 확률이라 크기가 같다 (순위 1위 평균 V12 0.0632 / v3 0.0663, 20위 0.0070 / 0.0070).
결합 (`analysis/ens_sim.py` 1절에서 고른 설계):
  후보 = V12 상위 20 ∪ v3 상위 20
  점수 = s12 + w × s3. 한쪽 상위 100에 없는 상품은 그 유저의 그쪽 100위 점수로 채움. 동점이면 V12 순위
결과: w = 1 → 리더보드 0.08532. 순위 역수 결합 최고(0.08567)보다 낮음 (README 6-3절).

    python scripts/V12_L3AEQwenCandidates/ens_pavg.py <v3 top100 npz> [w ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ens12 import v12_scores  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

TOPN = 100


def v12_top100():
    """V12 최종 점수(mix12.py와 같은 계산)의 유저별 상위 100. 제출 때처럼 점수를 float32로 저장했다 읽은 값과 같게 맞춘다."""
    s = v12_scores()
    key = s.index.to_numpy()
    u, i, sc = key // 100000, key % 100000, s.to_numpy().astype(np.float32)
    o = np.lexsort((-sc, u))
    u, i, sc = u[o], i[o], sc[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    r = np.arange(len(u)) - np.repeat(first, np.diff(np.r_[first, len(u)])) + 1
    keep = r <= TOPN
    return pd.DataFrame({"u": u[keep].astype(np.int64), "i": i[keep].astype(np.int64), "s": sc[keep].astype(np.float64)})


def v3_top100(path):
    z = np.load(path, allow_pickle=False)
    return pd.DataFrame({"u": z["user_id"].astype(np.int64), "i": z["item_id"].astype(np.int64),
                         "s": z["final_score"].astype(np.float64)})


def main():
    t0 = time.time()
    v3_path = Path(sys.argv[1])
    weights = [float(x) for x in sys.argv[2:]] or [1.0]
    A, B = v12_top100(), v3_top100(v3_path)
    for d in (A, B):  # 두 파일 모두 유저별 점수 내림차순
        d["r"] = d.groupby("u").cumcount() + 1
    assert (B.groupby("u").s.apply(lambda x: (np.diff(x.to_numpy()) <= 1e-9).all())).all(), "v3 파일이 점수순이 아님"
    log(f"V12 상위 100 {len(A):,}행, v3 재실행 상위 100 {len(B):,}행 ({time.time() - t0:.0f}s)")
    fa, fb = A.groupby("u").s.min().rename("fa"), B.groupby("u").s.min().rename("fb")
    C = pd.concat([A.loc[A.r <= K, ["u", "i"]], B.loc[B.r <= K, ["u", "i"]]]).drop_duplicates()
    C = C.merge(A.rename(columns={"s": "sa", "r": "ra"}), on=["u", "i"], how="left")
    C = C.merge(B.rename(columns={"s": "sb", "r": "rb"}), on=["u", "i"], how="left")
    C = C.merge(fa, left_on="u", right_index=True).merge(fb, left_on="u", right_index=True)
    C["sa"] = C.sa.fillna(C.fa)
    C["sb"] = C.sb.fillna(C.fb)
    C["ra"] = C.ra.fillna(10_000)
    log(f"후보 유저당 {len(C) / C.u.nunique():.2f}개 (V12 상위 20 ∪ v3 상위 20)")
    top12 = A[A.r <= K].groupby("u").i.apply(set).to_dict()
    top3 = B[B.r <= K].groupby("u").i.apply(set).to_dict()
    tu = load_test_users()
    seen = user_item_sets(load_train())
    for w in weights:
        D = C.assign(p=C.sa + w * C.sb).sort_values(["u", "p", "ra"], ascending=[True, False, True], kind="stable")
        D = D[D.groupby("u").cumcount() < K]
        recs = {int(a): [int(x) for x in L] for a, L in D.groupby("u").i.apply(list).items()}
        d12 = np.mean([K - len(set(recs[int(a)]) & top12[int(a)]) for a in tu])
        d3 = np.mean([K - len(set(recs[int(a)]) & top3[int(a)]) for a in tu])
        nm = f"kwonyeonghun_V12_ens_pavg_v3r_w{w:g}"
        log(f"w={w:g}: V12와 유저당 {d12:.2f}개, v3 재실행과 {d3:.2f}개 다름 → {nm}")
        save_submission(recs, tu, nm, seen=seen)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
