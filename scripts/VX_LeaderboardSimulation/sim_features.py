"""[V9 관문] 리더보드 재현(가짜 리더보드)용 fold 생성 — 담당: kwonyeonghun (권영훈)

실제 리더보드: 전체 이력의 20%가 test → 숨긴 정답 = 보이는 이력(train)의 25%.
가짜 리더보드: 각 유저 train의 20%를 가짜 test(H)로 숨김 → 숨긴 정답 = 보이는 이력(V, train의 80%)의 25%. 비율이 실제와 같다.
(V2의 안쪽 검증은 바깥을 10%만 숨겨 이 비율이 11%였고, 분위 매핑 효과를 리더보드와 반대로 재현했다: −0.38% vs +2.0%)

    python sim_features.py --deploy               # V로 feature, H로 라벨  (실제 제출 fold에 해당)
    python sim_features.py --inner 1 --ratio 0.1  # V를 다시 10% 나눈 안쪽 fold (실제 학습 fold = 지금 방식)
    python sim_features.py --inner 1 --ratio 0.2  # 20%로 나눈 안쪽 fold (숨긴 비율을 test에 맞춘 학습 fold)
    (--mode temporal: 가짜 test = 각 유저의 가장 최근 20%. 안쪽 fold는 그대로 무작위 = 지금 방식)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "V8_MultiFold16_RankerBlend"))  # V8 코드 그대로 사용 (features.py가 src/ 경로도 추가)

from features import FeatureBuilderV3, label, load_M, log  # noqa: E402
import gpu  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

SIM_SEED, SIM_RATIO = 777, 0.2


def sim_split(mode="random"):
    """(V, H): 유저별 train의 20%를 가짜 test로. mode="temporal"이면 각 유저의 가장 최근 20%."""
    return split_per_user(load_train(), val_ratio=SIM_RATIO, seed=SIM_SEED, mode=mode)


def path(inner=None, ratio=None, mode="random") -> Path:
    base = f"kwonyeonghun_F9S{SIM_SEED}_d" if mode == "random" else "kwonyeonghun_F9T_d"
    return OUTPUT_DIR / (base + ".pkl" if inner is None else base + f"_r{round(ratio * 100)}_i{inner}.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--inner", type=int, default=None)
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("--mode", default="random", choices=["random", "temporal"], help="가짜 test를 숨기는 방식")
    args = ap.parse_args()
    out = path(mode=args.mode) if args.deploy else path(args.inner, args.ratio, args.mode)
    if out.exists() or out.with_name(out.stem + "_A.pkl").exists():
        log(f"이미 있음: {out.name}")
        return
    V, H = sim_split(args.mode)
    if args.deploy:
        tr, va = V, H
    else:
        tr, va = split_per_user(V, val_ratio=args.ratio, seed=args.inner)
    log(f"계산 장치: {gpu.device_name()} | {out.name}: 보이는 이력 {len(tr):,}건, 숨긴 정답 {len(va):,}건 "
        f"(숨긴/보이는 {len(va) / len(tr):.3f})")
    t = time.time()
    M = load_M()
    F = label(FeatureBuilderV3(tr, M).build(np.sort(va["user_id"].unique())), va)
    pd.to_pickle(F, out)
    log(f"저장: {out.name}  {len(F):,}행 x {F.shape[1]}열, 유저당 {len(F) / F['user_id'].nunique():.0f}개, "
        f"후보 안 정답 {int(F['y'].sum()):,} / {len(va):,} ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
