#!/bin/bash
# [Ligne Maginot / 마지노선 작전] V13 두 번째 독립 실행 (새 분할 시드로 fold·P를 다시 만들어 1차 실행과 평균내기 위한 것) — gnoesj
# 준비(노드 Claude가 1회): W/dm_v13b 에 코드 복사 + v13cfg.py 설정 3줄 변경 + 1차 실행의 decision.json·평가 기준 파일 복사
# 띄우기 (1차 실행이 끝나고 gpu-cuda 컨테이너를 정리한 뒤):
#   cd ~/docker && ./run.sh bash /shared_dir/gnoesj_v13_node/start_v13b.sh
# 컨테이너가 다시 시작되면 이 스크립트가 처음부터 다시 돌고, 각 단계는 끝난 파일을 건너뛴다.
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR=$W/data
export HF_HOME=$W/hf_cache
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH=$W/atomic
export V13_FORCE=1                      # 판정은 1차 실행에서 끝났으므로 final·mix가 decision.json의 go와 상관없이 진행
source $W/venv/bin/activate
cd $W/dm_v13b
mkdir -p $W/result_b
LOG=$W/result_b/main.txt
D=scripts/V13_FreedomRCandidates

echo "===== $(date '+%m-%d %H:%M:%S') 시작 (재시작이면 끝난 파일은 건너뜀)" >> $LOG
if [ -d outputs/V13 ]; then
  find outputs/V13 -name "*.__part__*" -print -delete >> $LOG
  find outputs/V13 -name "xgb_s*.json" | while read f; do [ -f "${f%.json}.trees" ] || { echo "짝 없는 모델 삭제: $f"; rm -f "$f"; }; done >> $LOG
  find outputs/V13 -name "mlp_s*.pt" | while read f; do [ -f "${f%.pt}.epochs" ] || { echo "짝 없는 모델 삭제: $f"; rm -f "$f"; }; done >> $LOG
fi
mkdir -p outputs/V13/logs
run() {  # 단계 이름, 스크립트, 인자...
  local name=$1; shift
  echo "$(date '+%H:%M:%S') ▶ $name 시작" | tee -a $LOG
  python -X utf8 -u "$@" >> outputs/V13/logs/$name.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "$(date '+%H:%M:%S') ✖ $name 실패 (exit $rc) — outputs/V13/logs/$name.log 확인" | tee -a $LOG; return $rc; fi
  echo "$(date '+%H:%M:%S') ✔ $name 완료" | tee -a $LOG
}
run prep_embeddings $D/prep_embeddings.py \
  && run build_gate $D/v13_build.py --stage gate \
  && run build_rest $D/v13_build.py --stage rest \
  && run final $D/final13.py \
  && run mix $D/mix13.py \
  && { cp -f outputs/V13/v13_ranks100.pkl $W/result_b/v13b_ranks100.pkl; cp -f submissions/*V13* $W/result_b/ 2>/dev/null; \
       mkdir -p $W/result_b/logs && cp -rf outputs/V13/logs/. $W/result_b/logs/; echo "$(date '+%H:%M:%S') 전체 완료" | tee -a $LOG; }
echo "===== $(date '+%m-%d %H:%M:%S') 끝" >> $LOG
sleep infinity
