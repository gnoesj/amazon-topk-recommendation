"""[V11 순위 목적 2단계 보조] 섞는 방식(z점수)이 순위 모델을 불리하게 했나 — 점수 크기와 무관한 유저 안 순위로 다시 섞기 — 담당: kwonyeonghun (권영훈)

rank_local.py 결과: z점수로 섞으면 모든 w > 0에서 V10 로컬보다 낮음. 순위 모델 margin은 꼬리가 길어 작은 비중으로도 상위권을 흔들 수 있음.
여기서는 점수 = (1 − w)/(60 + 순위_V10) + w/(60 + 순위_추가) (RRF, 순위는 유저 안 전체 후보 기준)로 같은 교차 평가를 반복한다.
저장된 예측만 씀: V11_rank_local/ndcg_t20/margin.npy, V10_local/pred10.npz, V9_local/pred9.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
KK = 60


def main():
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    D10 = OUTPUT_DIR / "V10_local"
    dec = json.loads((D10 / "decision.json").read_text())
    p10, p9 = dict(np.load(D10 / "pred10.npz")), dict(np.load(OUTPUT_DIR / "V9_local" / "pred9.npz"))
    src = {"": p9, "F": p10}
    P = {k: src[dec[k]][k] for k in ("xgb", "cat", "mlp")}
    base = MF.blend(P, dec["w_cat"], dec["w_mlp"]).astype(np.float64)
    mr = np.load(OUTPUT_DIR / "V11_rank_local" / "ndcg_t20" / "margin.npy").astype(np.float64)

    y = np.isin(u.astype(np.int64) * 100000 + i, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    pos = np.searchsorted(usB, u)
    nU = len(usB)

    def urank(score):
        o = np.lexsort((-score, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        r = np.empty(len(o), np.float64)
        r[o] = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)])) + 1
        return r

    def hits(score):
        r = urank(score)
        top = np.flatnonzero((r <= K) & y)
        return np.bincount(pos[top], minlength=nU).astype(float)

    rate = lambda h: h.sum() / den.sum()  # noqa: E731
    rb = urank(base)
    h_v10 = hits(-rb)
    log(f"V10 로컬 혼합 {rate(h_v10):.5f}")
    half = np.random.default_rng(7).random(nU) < 0.5  # v10_local.py와 같은 나눔
    res = {}
    for k, s in {"ndcg_t20": mr, "대조군 binary XGB": P["xgb"].astype(np.float64)}.items():
        ra = urank(s)
        H = {w: hits((1 - w) / (KK + rb) + w / (KK + ra)) for w in WS}
        log(f"== RRF + {k}: " + ", ".join(f"w{w}: {rate(H[w]):.5f}" for w in WS))
        cvh, ch = np.zeros(nU), []
        for h in (half, ~half):
            w = max(WS, key=lambda w: H[w][h].sum())
            ch.append(w)
            cvh[~h] = H[w][~h]
        res[k] = cvh
        log(f"   교차 선택 {rate(cvh):.5f} (고른 w {ch})")
        R.paired(f"RRF + {k} 교차 − V10 로컬", cvh, h_v10, den)


if __name__ == "__main__":
    main()
