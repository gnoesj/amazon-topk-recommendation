"""V6 전체 실행: 로컬 비교(XGBoost vs CatBoost vs 혼합) → CatBoost 모델·예측 → 제출 파일. 이미 만든 것은 건너뜀.

V6는 V3의 fold·랭커, V4·V5의 서브샘플 fold와 XGBoost 예측 캐시를 그대로 씁니다. 없으면 V3 → V5의 run_all.py를 먼저 실행하세요.

    python scripts/V6_XGB_CatBoost_RankerBlend/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V6_pipeline.log"
SUBS = [str(s) for s in range(3, 16)]
STEPS = [[HERE / "analysis" / "v6_local.py", "--kinds", "xgb", "cat"]]
STEPS += [[HERE / "ranker.py", "final", "--feats", "raw", "--rounds", "1800", "--n-models", "3",
           "--extra-subsamples", *SUBS, "--p-weights", "0.5", "--cat-weights", "0.3", "--cat-subsamples", *SUBS]]


def main():
    LOG.parent.mkdir(exist_ok=True)
    for st in STEPS:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [run_all] start {st[0].name} {' '.join(map(str, st[1:]))}" + "\n")
            f.flush()
            code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", str(st[0]), *map(str, st[1:])], cwd=ROOT,
                                   stdout=f, stderr=subprocess.STDOUT)
            f.write(f"{time.strftime('%H:%M:%S')} [run_all] end exit={code}" + "\n")
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
