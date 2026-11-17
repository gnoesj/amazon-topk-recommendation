"""V5 전체 실행: 서브샘플 fold(분할 시드 3~15) 생성 → 서브샘플 16개 혼합 제출 파일. 이미 만든 것은 건너뜀.

V5는 V3의 fold(o42·o1·o2·test)와 학습된 랭커를 그대로 씁니다. 없으면 V3의 run_all.py를 먼저 실행하세요.
V4를 실행했다면 분할 시드 3~7 fold와 서브샘플 예측 캐시(outputs/kwonyeonghun_V4_P*_raw.pkl)를 재사용합니다.

    python scripts/V5_SubsampleEnsemble16/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V5_pipeline.log"
SEEDS = [str(s) for s in range(3, 16)]
STEPS = [[HERE / "features.py", "--outer", s] for s in SEEDS]
STEPS += [[HERE / "ranker.py", "final", "--feats", "raw", "--rounds", "1800", "--n-models", "3",
           "--extra-subsamples", *SEEDS, "--p-weights", "0.5"]]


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
