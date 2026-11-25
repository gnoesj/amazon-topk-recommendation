"""[V13 팀 앙상블] 팀 시스템 여러 개를 순위 역수 가중합(RRF)으로 결합 — 권영훈 V12(전체 후보 점수) + 팀원 제출 목록들 — 담당: kwonyeonghun (권영훈)

V11·V12 앙상블(ens11.py, ens12.py)과 같은 방식을 짝 여러 개로 일반화:
  점수(u, i) = w12 / (k + r12) + Σ_s w_s / (k + r_s),  k = 60
  r12 = V12 최종 점수로 매긴 유저 후보 안 순위 (상위 100까지, 없으면 700)
  r_s = 팀원 제출 목록의 순위 (1~20, 목록에 없으면 30)
근거: V12 + v3(각 0.08490, 겹침 15.68) 결합이 0.08567(+0.91%). 비슷하게 강하고 서로 다른 짝일수록 이득.
  11/22 받은 파일: 박준영 v4 (LB 0.08463, v3와 같은 계열 → 겹침 17.35), 최상윤 V10 (LB 0.08466, 다른 계열 → 겹침 15.95~16.15).

    python scripts/V12_L3AEQwenCandidates/ens_team.py <이름 태그> <V12 가중치> <CSV 경로>:<가중치> [<CSV 경로>:<가중치> ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ens12 import KK, MISS12, TOPN, v12_scores  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

MISS = 30


def v12_ranks():
    cache = OUTPUT_DIR / "kwonyeonghun_V12_ranks100.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    s = v12_scores()
    key = s.index.to_numpy()
    u, i, sc = key // 100000, key % 100000, s.to_numpy()
    o = np.lexsort((-sc, u))
    u, i = u[o], i[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    r = np.arange(len(u)) - np.repeat(first, np.diff(np.r_[first, len(u)])) + 1
    keep = r <= TOPN
    out = {}
    for uu, ii, rr in zip(u[keep], i[keep], r[keep]):
        out.setdefault(int(uu), {})[int(ii)] = int(rr)
    pd.to_pickle(out, cache)
    return out


def main():
    t0 = time.time()
    tag, w12 = sys.argv[1], float(sys.argv[2])
    parts = [a.rsplit(":", 1) for a in sys.argv[3:]]
    lists = []
    for p, w in parts:
        d = pd.read_csv(p)
        lists.append((Path(p).stem, float(w), {int(a): [int(x) for x in b.split()] for a, b in zip(d.user_id, d.item_id)}))
    r12 = v12_ranks()
    log(f"V12 순위 ({time.time() - t0:.0f}s). 짝: V12 x{w12:g}, " + ", ".join(f"{n} x{w:g}" for n, w, _ in lists))
    tu = load_test_users()
    recs, diff12, diffs = {}, [], {n: [] for n, _, _ in lists}
    for a in tu:
        a = int(a)
        d12 = r12.get(a, {})
        top12 = sorted(d12, key=d12.get)[:K]
        ranks = [(w, {it: k + 1 for k, it in enumerate(L[a])}) for _, w, L in lists]
        cand = set(top12).union(*[set(rk) for _, rk in ranks])
        score = {it: w12 / (KK + d12.get(it, MISS12)) + sum(w / (KK + rk.get(it, MISS)) for w, rk in ranks) for it in cand}
        top = sorted(cand, key=lambda it: (-score[it], d12.get(it, MISS12)))[:K]
        recs[a] = top
        diff12.append(K - len(set(top) & set(top12)))
        for (n, _, L) in lists:
            diffs[n].append(K - len(set(top) & set(L[a])))
    nm = f"kwonyeonghun_V13_team_{tag}_rrf{KK}"
    log(f"{tag}: 결과가 V12와 유저당 {np.mean(diff12):.2f}개, " + ", ".join(f"{n[:30]}와 {np.mean(v):.2f}개" for n, v in diffs.items())
        + f" 다름 → {nm}")
    save_submission(recs, tu, nm, seen=user_item_sets(load_train()))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
