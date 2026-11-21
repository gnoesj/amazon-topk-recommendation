"""[V12 팀 앙상블] 박준영 v3(제출 목록, LB 0.08490)와 권영훈 V12(전체 후보 점수, LB 0.08490)를 순위 역수 가중합(RRF)으로 결합 — 담당: kwonyeonghun (권영훈)

V11 앙상블(ens11.py, v3 + V10)과 같은 방식. 그때는 V10이 v3보다 1.3% 약하고 겹침 16.30/20이라 효과가 +0.00004뿐이었음.
지금은 두 시스템의 LB가 같고(0.08490) 겹침이 15.68/20으로 더 다름 → 오류 상쇄 여지가 더 큼.
결합: 점수(u, i) = w3 / (k + r3) + 1 / (k + r12)
  r3  = v3 제출 목록의 순위 (1~20). 목록에 없으면 MISS3 = 30
  r12 = V12 최종 점수(mix12.py와 같은 계산)로 매긴 그 유저 후보 안 순위. 후보에 없으면 MISS12 = 700
  k = 60 (RRF 표준값). 두 시스템이 같은 점수라 w3 = 1이 기본, 비교용 0.67·1.5.

    python scripts/V12_L3AEQwenCandidates/ens12.py <v3 제출 CSV 경로> [w3 ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

KK, MISS3, MISS12, TOPN = 60, 30, 700, 100
P_SUBS = list(range(16, 24))


def v12_scores():
    """mix12.py와 같은 V12 최종 점수 (index = user*100000 + item)."""
    dec = json.loads((OUTPUT_DIR / "V12_local" / "decision.json").read_text())
    wc, wm = dec["w_cat"], dec["w_mlp"]

    def b(X):
        return pd.DataFrame({"pred": MF.blend(X, wc, wm).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

    Qb = b(pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V12_Q.pkl"))
    Pb = R._avg_subsamples([b(pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_V12_P{s}.pkl")) for s in P_SUBS], len(P_SUBS))
    return R._blend(Qb, Pb, 0.5)["pred"]


def main():
    t0 = time.time()
    v3_path = Path(sys.argv[1])
    ratios = [float(x) for x in sys.argv[2:]] or [1.0, 0.67, 1.5]
    s = v12_scores()
    key = s.index.to_numpy()
    u, i, sc = key // 100000, key % 100000, s.to_numpy()
    o = np.lexsort((-sc, u))
    u, i = u[o], i[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    r = np.arange(len(u)) - np.repeat(first, np.diff(np.r_[first, len(u)])) + 1
    keep = r <= TOPN
    r12 = {}
    for uu, ii, rr in zip(u[keep], i[keep], r[keep]):
        r12.setdefault(int(uu), {})[int(ii)] = int(rr)
    log(f"V12 점수 재계산·순위 ({time.time() - t0:.0f}s), 유저 {len(r12):,}")
    sub = pd.read_csv(v3_path)
    v3 = {int(a): [int(x) for x in b.split()] for a, b in zip(sub.user_id, sub.item_id)}
    v12_top = {a: sorted(d, key=d.get)[:K] for a, d in r12.items()}
    tu = load_test_users()
    seen = user_item_sets(load_train())
    log(f"v3와 V12 겹침: 유저당 {np.mean([len(set(v3[int(a)]) & set(v12_top[int(a)])) for a in tu]):.2f}/20")
    for w3 in ratios:
        recs, d3, d12 = {}, [], []
        for a in tu:
            a = int(a)
            ranks3 = {it: k + 1 for k, it in enumerate(v3[a])}
            d = r12.get(a, {})
            cand = set(ranks3) | set(v12_top.get(a, []))
            score = {it: w3 / (KK + ranks3.get(it, MISS3)) + 1.0 / (KK + d.get(it, MISS12)) for it in cand}
            top = sorted(cand, key=lambda it: (-score[it], ranks3.get(it, MISS3)))[:K]
            recs[a] = top
            d3.append(K - len(set(top) & set(v3[a])))
            d12.append(K - len(set(top) & set(v12_top.get(a, []))))
        nm = f"kwonyeonghun_V12_ens_v3w{w3:g}_rrf{KK}"
        log(f"v3 가중치 {w3:g}: v3와 유저당 {np.mean(d3):.2f}개, V12와 {np.mean(d12):.2f}개 다름 → {nm}")
        save_submission(recs, tu, nm, seen=seen)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
