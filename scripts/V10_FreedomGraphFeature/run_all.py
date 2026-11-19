"""V10 전체 실행: fold 41개 FREEDOM 특징 → 로컬 비교·조합 결정 → (go일 때) FREEDOM 랭커 학습·예측 캐시 → 혼합·제출 파일(새 프로세스).
이미 만든 것은 건너뜀.
V9의 학습 표본 파일·로컬 예측·제출 캐시와 V8의 서브샘플 fold(16~23)·test fold가 필요합니다.

    python scripts/V10_FreedomGraphFeature/run_all.py   (로그: outputs/V10_pipeline.log)
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V10_pipeline.log"
STEPS = [[HERE / "freedom_feats.py"], [HERE / "analysis" / "v10_local.py"], [HERE / "final10.py"], [HERE / "mix10.py"]]  # 혼합은 새 프로세스


def main():
    for st in STEPS:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [run_all] start {st[0].name}\n")
            f.flush()
            code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", *map(str, st)], cwd=ROOT,
                                   stdout=f, stderr=subprocess.STDOUT)
            f.write(f"{time.strftime('%H:%M:%S')} [run_all] end exit={code}\n")
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
