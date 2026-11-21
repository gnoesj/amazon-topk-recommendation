#!/usr/bin/env bash
# [V12] 전체 실행: fold 생성 → 로컬 검증 → 최종 학습·예측 → 혼합·제출 파일. 단계마다 새 프로세스, 실패하면 멈춤.
#   bash scripts/V12_L3AEQwenCandidates/run12.sh                 # 전체
#   bash scripts/V12_L3AEQwenCandidates/run12.sh final12 mix12   # 일부 단계만
# 사전 조건: V9·V10 실행 결과(outputs/의 fold 표본 파일, V10_freedom/emb_*.npz, V9·V10 로컬 예측)가 있어야 함 (README 7절).
# 실행 중 RAM·디스크가 95%를 넘으면 멈추는 감시: powershell -File scripts/V12_L3AEQwenCandidates/watchdog_95.ps1 (따로 실행)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
mkdir -p outputs
PY="${PYTHON:-python} -X utf8 -u"
STEPS="${*:-v12_build v12_local final12 mix12}"
for step in $STEPS; do
  echo "$(date +%H:%M:%S) === $step 시작" >> outputs/V12_pipeline.log
  $PY "$HERE/$step.py" > "outputs/V12_$step.log" 2>&1 || { echo "$(date +%H:%M:%S) === $step 실패" >> outputs/V12_pipeline.log; exit 1; }
  echo "$(date +%H:%M:%S) === $step 완료" >> outputs/V12_pipeline.log
done
echo "$(date +%H:%M:%S) === 전체 완료" >> outputs/V12_pipeline.log
