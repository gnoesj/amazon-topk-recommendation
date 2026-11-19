"""V9 전체 실행: 새 학습 fold 16개(분할 시드 24~39, 표본 파일만 남김) → 로컬 비교(fold 16개 vs 32개) → 혼합 비중 교차 선택
→ 3종 랭커 최종 학습(fold 32개) + V8 비중(0.3, 0.2) 제출 파일 → 같은 모델·캐시로 V9 비중(0.4, 0.3) 제출 파일.
이미 만든 것은 건너뜁니다. P용 서브샘플 fold(16~23)와 제출 fold(test)는 V8에서 만든 것을 그대로 씁니다.

    python scripts/V9_MultiFold32_RankerBlend/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "outputs" / "V9_pipeline.log"
P_SUBS = [str(s) for s in range(16, 24)]
STEPS = [[HERE / "build_folds.py"], [HERE / "analysis" / "v9_local.py"], [HERE / "analysis" / "v9_weights.py"]]
FINAL = ["--feats", "raw", "--p-weights", "0.5", "--xgb-seeds", "42", "43", "44", "--cat-seeds", "42", "43",
         "--mlp-seeds", "42", "43", "44", "45", "46", "--p-subsamples", *P_SUBS]
STEPS += [[HERE / "ranker.py", "final", *FINAL, "--cat-weights", "0.3", "--mlp-weights", "0.2"]]  # 학습·예측 캐시 + V8 비중 파일
STEPS += [[HERE / "ranker.py", "final", *FINAL, "--cat-weights", "0.4", "--mlp-weights", "0.3"]]  # 같은 모델·캐시, V9 비중 (제출)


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
