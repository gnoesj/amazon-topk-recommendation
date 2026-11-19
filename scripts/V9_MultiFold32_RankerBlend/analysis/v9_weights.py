"""V9 혼합 비중 선택 — CatBoost가 fold 32개에서 크게 좋아져(+2.88%) V8 비중(0.3, 0.2)이 더는 최적이 아닐 수 있음.

fold 42 B 유저의 로컬 예측(V8: pred8.npz, V9: pred9.npz)으로 비중 격자를 평가.
비중을 고른 유저와 평가하는 유저가 겹치지 않도록 B 유저를 반으로 나눠 교차 선택 (한쪽에서 고르고 다른 쪽에서 평가).

    python scripts/V9_MultiFold32_RankerBlend/analysis/v9_weights.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

GRID = list(itertools.product([0.2, 0.3, 0.4, 0.5, 0.6], [0.1, 0.2, 0.3]))  # (CatBoost 비중, 신경망 비중)


def main():
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    p8 = dict(np.load(OUTPUT_DIR / "V8_local" / "pred8.npz"))
    p9 = dict(np.load(OUTPUT_DIR / "V9_local" / "pred9.npz"))

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float)

    H8 = {g: hits(MF.blend(p8, *g)) for g in GRID}
    H9 = {g: hits(MF.blend(p9, *g)) for g in GRID}
    log("== B 유저 전체 Recall@20 (CatBoost 비중, 신경망 비중): V8 / V9")
    for g in GRID:
        log(f"  {g}: {H8[g].sum() / den.sum():.5f} / {H9[g].sum() / den.sum():.5f}")
    half = np.random.default_rng(7).random(len(usB)) < 0.5

    def cv(H):
        out, ch = np.zeros(len(usB)), []
        for h in (half, ~half):
            g = max(GRID, key=lambda g: H[g][h].sum())
            ch.append(g)
            out[~h] = H[g][~h]
        return out, ch

    c8, ch8 = cv(H8)
    c9, ch9 = cv(H9)
    log(f"== 교차 선택 비중: V8 {ch8}, V9 {ch9}")
    log(f"  교차 선택 Recall@20: V8 {c8.sum() / den.sum():.5f}, V9 {c9.sum() / den.sum():.5f}")
    R.paired("V9(교차 선택 비중) − V8(교차 선택 비중)", c9, c8, den)
    R.paired("V9(교차 선택 비중) − V8(제출 비중 0.3, 0.2)", c9, H8[(0.3, 0.2)], den)
    R.paired("V9(0.4, 0.3) − V8(0.3, 0.2)  [참고: 비중을 같은 유저에서 고름]", H9[(0.4, 0.3)], H8[(0.3, 0.2)], den)


if __name__ == "__main__":
    main()
