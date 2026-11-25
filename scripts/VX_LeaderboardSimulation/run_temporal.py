"""[V9 관문 3] 최근 구매 기준 가짜 리더보드: 각 유저의 가장 최근 20%를 가짜 test로 → 배포 fold 1 + 안쪽(무작위 10%) fold 3 → 평가.
메타 평점 수·평균 평점 누수 조건도 실제와 맞춤 (sim_leak.py). 이미 만든 것은 건너뜀. 로그: outputs/V9sim_temporal.log
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V9sim_temporal.log"
STEPS = [[HERE / "sim_features.py", "--deploy", "--mode", "temporal"]]
STEPS += [[HERE / "sim_features.py", "--inner", str(k), "--ratio", "0.1", "--mode", "temporal"] for k in (1, 2, 3)]
STEPS += [[HERE / "sim_leak.py", "--mode", "temporal"]]


def main():
    for st in STEPS:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [run_temporal] start {st[0].name} {' '.join(map(str, st[1:]))}\n")
            f.flush()
            code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", *map(str, st)], cwd=ROOT,
                                   stdout=f, stderr=subprocess.STDOUT)
            f.write(f"{time.strftime('%H:%M:%S')} [run_temporal] end exit={code}\n")
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
