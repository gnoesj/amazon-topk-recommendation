"""[V9 관문] 전체 실행: 가짜 리더보드 fold 7개(배포 1 + 안쪽 10% 3 + 안쪽 20% 3) → 랭커 학습·평가. 이미 만든 것은 건너뜀.

    python scripts/VX_LeaderboardSimulation/run_gate.py   (로그: outputs/V9sim_gate.log)
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V9sim_gate.log"
STEPS = [[HERE / "sim_features.py", "--deploy"]]
STEPS += [[HERE / "sim_features.py", "--inner", str(k), "--ratio", r] for r in ("0.1", "0.2") for k in (1, 2, 3)]
STEPS += [[HERE / "sim_gate.py"]]


def main():
    for st in STEPS:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [run_gate] start {st[0].name} {' '.join(map(str, st[1:]))}\n")
            f.flush()
            code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", *map(str, st)], cwd=ROOT,
                                   stdout=f, stderr=subprocess.STDOUT)
            f.write(f"{time.strftime('%H:%M:%S')} [run_gate] end exit={code}\n")
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
