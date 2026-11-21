"""[V11] 팀 앙상블 — 박준영 v3(제출 목록)와 권영훈 V10(전체 후보 점수)을 순위 역수 가중합(RRF)으로 결합 — 담당: kwonyeonghun (권영훈)

근거: 서로 다르게 만든 강한 시스템을 섞으면 오류가 상쇄된다 (V6·V7·V10의 랭커 섞기가 매번 리더보드로 이어짐).
  v3와 V10은 유저당 3.70개가 다르고(겹침 16.30/20), 다른 상품은 양쪽 모두 목록 아래쪽(16~20위)에 몰려 있다.
결합: 점수(u, i) = w3 / (k + r3) + w10 / (k + r10)
  r3  = v3 제출 목록의 순위 (1~20). 목록에 없으면 MISS3 = 30으로 가정 (v3 점수는 받지 못함)
  r10 = V10 혼합 점수로 매긴 그 유저 후보 안 순위 (20위 밖도 앎). 후보에 없으면 MISS10 = 700
  k = 60 (RRF 표준값). w3/w10 비율만 바꿔 여러 파일을 만든다 (v3가 리더보드 0.0849로 V10 0.0838보다 강함).
V10 점수는 mix10.py와 같은 방식으로 V9·V10 예측 캐시에서 다시 계산한다 (새 프로세스에서 실행).

    python scripts/V11_TeamEnsemble_RRF/ens11.py <v3 제출 CSV 경로> [w3 비율 ...]
"""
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

KK, MISS3, MISS10, TOPN = 60, 30, 700, 100
P_SUBS = list(range(16, 24))
W_CAT, W_MLP = 0.4, 0.5  # V10 결정 (XGBoost·신경망 = FREEDOM 버전, CatBoost = V9)


def v10_scores():
    """mix10.py와 같은 V10 최종 점수 (index = user*100000 + item)."""
    def merged(v9, v10):
        X = v9.join(v10, how="inner")
        assert len(X) == len(v9)
        X["xgb"], X["mlp"] = X["xgbF"], X["mlpF"]
        return X

    def b(X):
        return pd.DataFrame({"pred": MF.blend(X, W_CAT, W_MLP).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

    Qb = b(merged(pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V9_Q_raw.pkl"), pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V10_Q_raw.pkl")))
    Pb = R._avg_subsamples([b(merged(pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_V9_P{s}_raw.pkl"),
                                     pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_V10_P{s}_raw.pkl"))) for s in P_SUBS], len(P_SUBS))
    return R._blend(Qb, Pb, 0.5)["pred"]


def main():
    t0 = time.time()
    v3_path = Path(sys.argv[1])
    ratios = [float(x) for x in sys.argv[2:]] or [1.0, 1.5, 2.0]
    s = v10_scores()
    key = s.index.to_numpy()
    u, i, sc = key // 100000, key % 100000, s.to_numpy()
    o = np.lexsort((-sc, u))
    u, i = u[o], i[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    r = np.arange(len(u)) - np.repeat(first, np.diff(np.r_[first, len(u)])) + 1
    keep = r <= TOPN
    r10 = {}
    for uu, ii, rr in zip(u[keep], i[keep], r[keep]):
        r10.setdefault(int(uu), {})[int(ii)] = int(rr)
    log(f"V10 점수 재계산·순위 ({time.time() - t0:.0f}s), 유저 {len(r10):,}")
    sub = pd.read_csv(v3_path)
    v3 = {int(a): [int(x) for x in b.split()] for a, b in zip(sub.user_id, sub.item_id)}
    v10_top = {a: sorted(d, key=d.get)[:K] for a, d in r10.items()}
    tu = load_test_users()
    seen = user_item_sets(load_train())
    for w3 in ratios:
        recs, d3, d10 = {}, [], []
        for a in tu:
            a = int(a)
            ranks3 = {it: k + 1 for k, it in enumerate(v3[a])}
            d = r10.get(a, {})
            cand = set(ranks3) | set(v10_top.get(a, []))
            score = {it: w3 / (KK + ranks3.get(it, MISS3)) + 1.0 / (KK + d.get(it, MISS10)) for it in cand}
            top = sorted(cand, key=lambda it: (-score[it], ranks3.get(it, MISS3)))[:K]
            recs[a] = top
            d3.append(K - len(set(top) & set(v3[a])))
            d10.append(K - len(set(top) & set(v10_top.get(a, []))))
        nm = f"kwonyeonghun_V11_ens_v3w{w3:g}_rrf{KK}"
        log(f"v3 가중치 {w3:g}: v3와 유저당 {np.mean(d3):.2f}개, V10과 {np.mean(d10):.2f}개 다름 → {nm}")
        save_submission(recs, tu, nm, seen=seen)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
