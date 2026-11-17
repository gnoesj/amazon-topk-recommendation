"""V4 전체 실행: V3 재현 검증 → 추가 서브샘플 fold 생성 → 제출 파일. 이미 만든 것은 건너뜀.

V4는 V3의 fold(o42·o1·o2·test)와 학습된 랭커를 그대로 씁니다. 없으면 V3의 run_all.py를 먼저 실행하세요.

    python scripts/V4_SubsampleEnsemble8_MixWeight/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V4_pipeline.log"
COMMON = ["final", "--feats", "raw", "--rounds", "1800", "--n-models", "3"]
STEPS = [
    # 1) 검증: 추가 서브샘플 없이 w=0.5 → V3 혼합 제출 파일과 같아야 함 (Q·P_42·P_1·P_2가 캐시돼 이후 재사용)
    [HERE / "ranker.py", *COMMON, "--extra-subsamples", "--p-weights", "0.5"],
    # 2) 추가 서브샘플 5개 (학습에 쓰지 않은 분할 시드)
    *[[HERE / "features.py", "--outer", s] for s in ("3", "4", "5", "6", "7")],
    # 3) 서브샘플 8개, P 비중 0.5 / 0.7
    [HERE / "ranker.py", *COMMON, "--extra-subsamples", "3", "4", "5", "6", "7", "--p-weights", "0.5", "0.7"],
]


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
