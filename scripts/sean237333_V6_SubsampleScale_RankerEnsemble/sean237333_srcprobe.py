"""기존 후보 출처별 효율·한계 기여 분석 (최상윤) — 후보 교체 가능성 저비용 확인. 학습 없음.

B1 × fold 42·1·2 기존 후보(유저당 약 647개, 17개 출처 비트). 출처마다:
  후보 수·정답 수·정답 밀도(‰), 그 출처'만' 가진 후보(제거하면 합집합에서 실제로 사라지는 후보)의 수·정답·밀도,
  V9 로컬 점수(0.6·xgbF16 + 0.4·mlp16) top-20 적중 중 그 출처만 가진 후보에서 나온 적중 수 (제거 시 직접 손실, 랭커 고정 가정).
'순서' 출처(ord_30)는 순서 정보 출처로 따로 표시.

    python .../sean237333_srcprobe.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
from features import SOURCES  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup, split_b  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402


def main() -> None:
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    rows = {}
    tot = {"n": 0, "gt": 0, "hit": 0}
    for o in (42, 1, 2):
        z = np.load(OUTPUT_DIR / f"sean237333_candB1_o{o}.npz")
        u, i, src = z["u"], z["i"], z["src"].astype(np.int64)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        y = np.array([it in gt.get(int(x), ()) for x, it in zip(u, i)], bool)
        p = 0.6 * np.load(X15.MDIR / f"predB1_o{o}_xgbF16.npy") + 0.4 * np.load(X15.MDIR / f"predB1_o{o}_mlp16.npy")
        rec = R.top_k(u, i, p)
        key = u * 100000 + i
        topk = set()
        for x, its in rec.items():
            topk.update(int(x) * 100000 + int(t) for t in its)
        intop = np.isin(key, np.fromiter(topk, np.int64))
        hit = intop & y
        tot["n"] += len(u); tot["gt"] += int(y.sum()); tot["hit"] += int(hit.sum())
        nsrc = np.zeros(len(src), np.int64)
        for j in range(len(SOURCES)):
            nsrc += (src >> j) & 1
        for j, (name, *_) in enumerate(SOURCES):
            has = ((src >> j) & 1).astype(bool)
            only = has & (nsrc == 1)
            r = rows.setdefault(name, dict.fromkeys(["후보", "정답", "단독 후보", "단독 정답", "단독 top-20 적중"], 0))
            r["후보"] += int(has.sum()); r["정답"] += int((has & y).sum())
            r["단독 후보"] += int(only.sum()); r["단독 정답"] += int((only & y).sum())
            r["단독 top-20 적중"] += int((only & hit).sum())
    D = pd.DataFrame(rows).T
    D["밀도‰"] = D["정답"] / D["후보"] * 1000
    D["단독 밀도‰"] = D["단독 정답"] / D["단독 후보"].clip(lower=1) * 1000
    D["유저당 단독 후보"] = D["단독 후보"] / (3 * len(B1))
    D["제거 시 Recall@20 손실(랭커 고정)"] = D["단독 top-20 적중"] / tot["hit"]
    D = D.sort_values("단독 밀도‰")
    pd.set_option("display.width", 250)
    log(f"== 기존 후보 출처별 (B1 × 3 fold, 후보 {tot['n']:,}, 정답 {tot['gt']:,}, 평균 밀도 {tot['gt'] / tot['n'] * 1000:.3f}‰, V9 top-20 적중 {tot['hit']:,})\n"
        + D.round(4).to_string())
    D.to_csv(OUTPUT_DIR / "sean237333_srcprobe.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
