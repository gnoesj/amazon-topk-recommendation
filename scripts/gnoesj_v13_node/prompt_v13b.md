[작전명: Ligne Maginot (마지노선) — V13 2차 독립 실행]

V13 1차 실행이 끝났으면, 새 분할 시드로 V13을 한 번 더 돌려서(2차 실행) 나중에 두 실행을 평균낼 거야. 권영훈 원본 코드(W/dm_v13)와 1차 결과는 건드리지 말고 아래 순서로 해 줘. W = ~/shared_dir/gnoesj_v13_node (컨테이너 안 /shared_dir/gnoesj_v13_node).

1. 1차 실행이 정말 끝났는지 확인해. W/result/main.txt에 "전체 완료"와 "끝" 줄이 있고, W/result/에 v13_ranks100.pkl과 제출 CSV가 있어야 해. 아니면 멈추고 알려 줘.

2. 2차 실행 코드 준비 (컨테이너 안에서, root 권한 파일이라):
   - W/dm_v13를 W/dm_v13b로 복사하되 outputs/와 submissions/는 빼 (예: rsync -a --exclude outputs --exclude submissions W/dm_v13/ W/dm_v13b/).
   - W/dm_v13b/scripts/V13_FreedomRCandidates/v13cfg.py에서 아래 세 줄만 바꿔. 바꾼 부분(diff)을 보여 줘.
     - TRAIN_FOLDS = [42, 1] if SMOKE else list(MF.TRAIN_FOLDS)  →  TRAIN_FOLDS = list(range(100, 132))
     - GATE_FOLDS = [42, 1] if SMOKE else [42, 1, 2]  →  GATE_FOLDS = [100, 101, 102]
     - P_SUBS = [16] if SMOKE else list(range(16, 24))  →  P_SUBS = list(range(140, 148))
   - 1차 실행의 판정 결과와 평가 기준 파일을 2차 실행 폴더로 복사해:
     - W/dm_v13/outputs/V13/decision.json → W/dm_v13b/outputs/V13/decision.json
     - W/dm_v13/outputs/V13/folds/o42_Beval_v12.pkl, o42_Beval_v13.pkl → W/dm_v13b/outputs/V13/folds/
   - W/start_v13b.sh가 있는지, bash -n으로 문법이 맞는지 확인해.

3. 컨테이너 교체: 지금 gpu-cuda 컨테이너는 1차 실행(start_v13.sh)이 끝나고 sleep 중이야. run.sh는 gpu-cuda가 떠 있으면 새로 띄우지 않고 그 안에서 실행하니까, docker stop gpu-cuda 후 docker rm gpu-cuda로 컨테이너만 지워 (/shared_dir 파일은 그대로 남아). 지우기 전에 docker inspect로 그 컨테이너 명령이 start_v13.sh인지 확인해.

4. 2차 실행 띄우기: cd ~/docker && nohup ./run.sh bash /shared_dir/gnoesj_v13_node/start_v13b.sh > /dev/null 2>&1 &
   - 띄운 뒤 컨테이너 이름·ID, docker inspect의 명령이 start_v13b.sh인지, W/result_b/main.txt 첫 줄, 시작 시각, 예상 종료 시각을 알려 줘.
   - 이 실행은 확인 실험·로컬 검증을 건너뛰어 (판정은 1차에서 끝남). 단계: prep_embeddings → build_gate(fold 100~102) → build_rest(fold 103~131, P 140~147, test) → final → mix.
   - 결과는 W/result_b/(v13b_ranks100.pkl, 제출 CSV, logs)에 모여.

지켜야 할 것: 1차 결과(W/result, W/dm_v13)와 권영훈 원본 코드는 수정·삭제하지 마. 대회 규칙(W/대회규칙.md)은 그대로 적용돼. 오류가 나면 해당 로그 마지막 30줄을 보여 주고 내 확인을 받아.
