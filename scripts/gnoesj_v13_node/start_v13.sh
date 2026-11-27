#!/bin/bash
# V13 본 실행 시작 스크립트 (GPU 대여 노드, 컨테이너 안에서 실행) — gnoesj
# 이 스크립트가 있는 폴더(W)가 작업 폴더다. 호스트 ~/shared_dir/gnoesj_v13_node = 컨테이너 /shared_dir/gnoesj_v13_node
# 띄우기:  cd ~/docker && ./run.sh bash /shared_dir/gnoesj_v13_node/start_v13.sh
# 수업 시간에 컨테이너가 멈췄다가 다시 시작되면 이 스크립트가 처음부터 다시 돈다.
# run_v13.py는 끝난 파일·모델을 건너뛰고 이어서 하므로 그대로 두면 된다.
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR=$W/data                 # 대회 데이터 5개 파일
export HF_HOME=$W/hf_cache              # Qwen3-Embedding-4B(약 8GB)를 한 번만 받도록 작업 폴더에 캐시
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH=$W/atomic             # 저장을 "임시 이름으로 다 쓴 뒤 이름 바꾸기"로 (atomic/sitecustomize.py)
source $W/venv/bin/activate
cd $W/dm_v13
mkdir -p $W/result

echo "===== $(date '+%m-%d %H:%M:%S') 시작 (재시작이면 끝난 단계는 건너뜀)" >> $W/result/main.txt
# 지난번에 끊긴 흔적 정리: 쓰다 만 임시 파일, 짝 파일(.trees/.epochs) 없이 남은 모델 (저장 직후 끊긴 경우)
if [ -d outputs/V13 ]; then
  find outputs/V13 -name "*.__part__*" -print -delete >> $W/result/main.txt
  find outputs/V13 -name "xgb_s*.json" | while read f; do [ -f "${f%.json}.trees" ] || { echo "짝 없는 모델 삭제: $f"; rm -f "$f"; }; done >> $W/result/main.txt
  find outputs/V13 -name "mlp_s*.pt" | while read f; do [ -f "${f%.pt}.epochs" ] || { echo "짝 없는 모델 삭제: $f"; rm -f "$f"; }; done >> $W/result/main.txt
fi

V3_ARG=""
[ -f $W/v3.csv ] && V3_ARG="--v3 $W/v3.csv"   # 박준영 v3 제출 파일을 W/v3.csv로 두면 마지막에 앙상블까지
[ -f $W/FORCE ] && V3_ARG="$V3_ARG --force"     # 사용자가 W/FORCE 파일을 만들면 판정(+0.6%·로컬)에 못 미쳐도 끝까지 (재시작 때도 유지)
python scripts/V13_FreedomRCandidates/run_v13.py $V3_ARG 2>&1 | tee -a $W/result/main.txt

# 결과 모으기 (RustDesk 파일 전송으로 노트북에 받기)
cp -f submissions/*V13* $W/result/ 2>/dev/null
cp -f outputs/V13/gate.json outputs/V13/decision.json $W/result/ 2>/dev/null
cp -f outputs/V13/v13_ranks100.pkl $W/result/ 2>/dev/null   # 유저별 V13 상위 100 순위 (v3 상위 100과 앙상블용)
mkdir -p $W/result/logs && cp -rf outputs/V13/logs/. $W/result/logs/ 2>/dev/null
echo "===== $(date '+%m-%d %H:%M:%S') 끝" >> $W/result/main.txt
sleep infinity   # 끝난 뒤 컨테이너가 바로 다시 시작되며 같은 명령을 반복하지 않도록 대기
