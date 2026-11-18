"""V8 전체 실행: 로컬 비교(fold 3개 vs 16개) → 새 서브샘플 fold(분할 시드 16~23) 생성 → 3종 랭커 학습(fold 16개) → 제출 파일.
이미 만든 것은 건너뜁니다.

V8은 V3의 fold(o42·o1·o2·test)와 V4·V5의 서브샘플 fold(o3~o15)를 학습 데이터로 씁니다. 없으면 V3 → V5의 run_all.py를 먼저 실행하세요.
로컬 비교는 V6·V7의 로컬 예측(outputs/V6_local, V7_local)을 기준으로 씁니다.

    python scripts/V8_MultiFold16_RankerBlend/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V8_pipeline.log"
P_SUBS = [str(s) for s in range(16, 24)]
STEPS = [[HERE / "analysis" / "v8_local.py"]]
STEPS += [[HERE / "features.py", "--outer", s] for s in P_SUBS]
STEPS += [[HERE / "ranker.py", "final", "--feats", "raw", "--p-weights", "0.5", "--cat-weights", "0.3", "--mlp-weights", "0.2",
           "--xgb-seeds", "42", "43", "44", "--cat-seeds", "42", "43", "--mlp-seeds", "42", "43", "44", "45", "46",
           "--p-subsamples", *P_SUBS]]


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
