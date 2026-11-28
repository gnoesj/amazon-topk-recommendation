"""최종 제출 파일(LB 0.08604)을 만든다: 주 시스템(V13) 실행들의 상위 100 순위를 평균한 뒤 리뷰 선호 시스템(v3) 목록과 RRF로 결합.

  주 시스템 평균: s(i) = Σ_run 1/(60 + r_run(i))   (상위 100에 없으면 순위 700)
                  → 이 점수로 다시 매긴 순위를 주 시스템 순위로 쓴다
  최종 결합:      score(i) = w3/(60 + 리뷰 선호 순위) + 1/(60 + 주 시스템 순위)
                  리뷰 선호 목록(상위 20)에 없으면 30, 주 시스템 순위에 없으면 700, 동점은 리뷰 선호 순위로

주 시스템 실행을 하나만 넣으면 평균 없이 그 순위를 그대로 쓴다. 최종 제출은 두 PC에서 따로 돌린 V13 두 실행과 w3 = 0.9를 썼다.

    python "최종제출(해당 파일에 모두 정리함)/3_두시스템결합/combine_two_systems.py" \\
        --runs outputs/V13/v13_ranks100.pkl <두 번째 실행 폴더>/v13_ranks100.pkl \\
        --v3 submissions/<리뷰 선호 시스템 제출 파일>.csv --w3 0.9
"""
import argparse
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import K, SUBMISSION_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402

KK, MISS3, MISS13 = 60, 30, 700


class SafeUnpickler(pickle.Unpickler):
    """순위 파일(v13_ranks100.pkl)은 {user: {item: rank}} 기본 자료형만 담는다. 그 밖의 객체는 막는다."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_ranks(p):
    with open(p, "rb") as f:
        return SafeUnpickler(f).load()


def load_csv(p):
    s = pd.read_csv(p)
    return {int(u): [int(x) for x in str(r).split()] for u, r in zip(s.user_id, s.item_id)}


def avg_ranks(rs, tu):
    out = {}
    for u in tu:
        cand = set().union(*(r[u] for r in rs))
        s = {i: sum(1.0 / (KK + r[u].get(i, MISS13)) for r in rs) for i in cand}
        order = sorted(cand, key=lambda i: (-s[i], sum(r[u].get(i, MISS13) for r in rs), i))
        out[u] = {i: k + 1 for k, i in enumerate(order)}
    return out


def ens(d13, v3, tu, w3):
    recs = {}
    for u in tu:
        d = d13[u]
        top13 = sorted(d, key=d.get)[:K]
        ranks3 = {it: k + 1 for k, it in enumerate(v3[u])}
        cand = set(ranks3) | set(top13)
        score = {it: w3 / (KK + ranks3.get(it, MISS3)) + 1.0 / (KK + d.get(it, MISS13)) for it in cand}
        recs[u] = sorted(cand, key=lambda it: (-score[it], ranks3.get(it, MISS3)))[:K]
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="주 시스템 실행별 v13_ranks100.pkl (1개 이상)")
    ap.add_argument("--v3", required=True, help="리뷰 선호 시스템 제출 CSV (상위 20)")
    ap.add_argument("--w3", type=float, default=0.9, help="리뷰 선호 시스템 비중 (최종 0.9)")
    ap.add_argument("--out", default=str(SUBMISSION_DIR), help="출력 폴더")
    a = ap.parse_args()

    tu = [int(u) for u in load_test_users()]
    seen = load_train().groupby("user_id")["item_id"].apply(set).to_dict()
    runs = [load_ranks(p) for p in a.runs]
    v3 = load_csv(a.v3)

    d13 = runs[0] if len(runs) == 1 else avg_ranks(runs, tu)
    recs = ens(d13, v3, tu, a.w3)

    assert all(len(v) == K and len(set(v)) == K for v in recs.values())
    n_seen = sum(len(set(recs[u]) & seen.get(u, set())) for u in tu)
    tag = "V13pair" if len(runs) > 1 else "V13"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{datetime.now():%m%d_%H%M}_{tag}_ens_v3w{a.w3:g}_rrf60.csv"
    pd.DataFrame({"user_id": tu, "item_id": [" ".join(map(str, recs[u])) for u in tu]}).to_csv(p, index=False)
    v3_overlap = np.mean([len(set(recs[u]) & set(v3[u])) for u in tu])
    print(f"{p.name}: 사용자 {len(tu):,}명, 이미 산 상품 {n_seen}개, 리뷰 선호 목록과 상위 20 겹침 {v3_overlap:.2f}개")


if __name__ == "__main__":
    main()
