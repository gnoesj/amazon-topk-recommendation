"""V9 후보 확대 로컬 실험: 새 후보를 넣은 fold(F12) 42·1·2 생성 → V6와 같은 랭커 학습 → V6 로컬과 비교. 이미 만든 것은 건너뜀.

    python scripts/VX_AgreementCandidates/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V9cand_pipeline.log"
STEPS = [[HERE / "features.py", "--outer", o] for o in ("42", "1", "2")]
STEPS += [[HERE / "analysis" / "cand_local.py", "--kinds", "xgb", "cat"]]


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
