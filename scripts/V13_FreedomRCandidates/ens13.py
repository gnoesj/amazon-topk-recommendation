"""[V13 7단계, 선택] 팀 앙상블 — V13 + 박준영 님 v3 제출 목록, 순위 역수 결합(RRF) — 담당: kwonyeonghun (권영훈)

V12 + v3 (각 0.08490)의 같은 비중 RRF가 리더보드 0.08567(팀 최고)이었다 (V12 README 6절). 같은 방식:
  점수(u, i) = w3 / (60 + v3 순위) + 1 / (60 + V13 순위)
  v3 목록에 없으면 순위 30, V13 상위 100에 없으면 700
v3 제출 파일(1120_1839_zobbo0408_interacted_ranker_v3.csv)은 박준영 님 결과물이라 저장소에 없음 → 권영훈·박준영 님께 받아서 경로로 준다.

    python ens13.py <v3 제출 CSV 경로> [w3, 기본 1]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v13cfg as C  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

KK, MISS3, MISS13 = 60, 30, 700


def main():
    t0 = time.time()
    v3_path = Path(sys.argv[1])
    w3 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    r13 = pd.read_pickle(C.OUT / "v13_ranks100.pkl")
    sub = pd.read_csv(v3_path)
    v3 = {int(a): [int(x) for x in b.split()] for a, b in zip(sub.user_id, sub.item_id)}
    tu = load_test_users()
    recs, d3, d13 = {}, [], []
    for a in tu:
        a = int(a)
        d = r13.get(a, {})
        top13 = sorted(d, key=d.get)[:K]
        ranks3 = {it: k + 1 for k, it in enumerate(v3[a])}
        cand = set(ranks3) | set(top13)
        score = {it: w3 / (KK + ranks3.get(it, MISS3)) + 1.0 / (KK + d.get(it, MISS13)) for it in cand}
        top = sorted(cand, key=lambda it: (-score[it], ranks3.get(it, MISS3)))[:K]
        recs[a] = top
        d3.append(K - len(set(top) & set(v3[a])))
        d13.append(K - len(set(top) & set(top13)))
    log(f"V13과 v3 겹침 유저당 {np.mean([len(set(v3[int(a)]) & set(sorted(r13.get(int(a), {}), key=r13.get(int(a), {}).get)[:K])) for a in tu]):.2f}/20, "
        f"결과는 v3와 {np.mean(d3):.2f}개, V13과 {np.mean(d13):.2f}개 다름")
    save_submission(recs, tu, f"kwonyeonghun_V13_ens_v3w{w3:g}_rrf{KK}", seen=user_item_sets(load_train()))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
