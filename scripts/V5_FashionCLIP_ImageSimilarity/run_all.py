"""V5 전체 실행: 이미지 다운로드·임베딩 → fold 생성(o42, o1, o2, test) → 로컬 비교(V3 대비) → 제출 파일 2개. 이미 만든 것은 건너뜀.

    python scripts/V5_FashionCLIP_ImageSimilarity/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V5_pipeline.log"
STEPS = [[HERE / "images.py", "download"], [HERE / "images.py", "embed"]]
STEPS += [[HERE / "features.py", "--outer", o] for o in ("42", "1", "2")] + [[HERE / "features.py", "--test"]]
STEPS += [[HERE / "analysis" / "v5_check.py"]]
STEPS += [[HERE / "ranker.py", "final", "--feats", "raw", "--rounds", "1800", "--n-models", "3"]]


def main():
    LOG.parent.mkdir(exist_ok=True)
    for st in STEPS:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [run_all] start {st[0].name} {' '.join(st[1:])}\n")
            f.flush()
            code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", str(st[0]), *st[1:]], cwd=ROOT,
                                   stdout=f, stderr=subprocess.STDOUT)
            f.write(f"{time.strftime('%H:%M:%S')} [run_all] end exit={code}\n")
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
