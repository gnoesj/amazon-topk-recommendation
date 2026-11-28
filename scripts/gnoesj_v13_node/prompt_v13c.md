[작전명: 잔당 소탕 — V13 3차 독립 실행]

마지노선(2차 실행, result_b)과 같은 방식으로 V13을 새 분할 시드로 한 번 더 돌릴 거야(3차 실행). 권영훈 원본 코드(W/dm_v13), 1차 결과(W/result), 2차 코드·결과(W/dm_v13b, W/result_b)는 건드리지 마. 단, 아래 2단계의 1차 fold 파일 삭제는 사용자가 허락한 것이야. W = ~/shared_dir/gnoesj_v13_node (컨테이너 안 /shared_dir/gnoesj_v13_node).

1. 2차 실행이 끝났는지 확인해. W/result_b/main.txt에 "전체 완료"와 "끝" 줄이 있고, W/result_b/v13b_ranks100.pkl이 있어야 해. 아니면 멈추고 알려 줘.

2. 디스크 확보: 3차 실행은 약 120GB가 필요한데 여유가 약 110GB야.
   - 1차 결과(W/result)는 사용자 노트북에 이미 받아 두었고, 3차에 필요한 평가 기준 파일은 W/dm_v13b/outputs/V13/folds/에 복사본이 있어.
   - 그래서 **W/dm_v13/outputs/V13/folds/ 폴더 하나만** 지워 (사용자 허락). W/dm_v13/outputs/V13의 다른 파일(decision.json, gate.json, logs, emb, models, pred_*.pkl, v13_ranks100.pkl)은 남겨 둬.
   - 지우기 전에 du -sh로 그 폴더 크기와, W/dm_v13b/outputs/V13/folds/o42_Beval_v12.pkl·o42_Beval_v13.pkl이 있는지 보여 주고 진행해. 지운 뒤 df -h ~/shared_dir 결과를 보여 줘.

3. 3차 실행 코드 준비 (컨테이너 안에서):
   - W/dm_v13를 W/dm_v13c로 복사하되 outputs/와 submissions/는 빼 (rsync -a --exclude outputs --exclude submissions W/dm_v13/ W/dm_v13c/).
   - W/dm_v13c/scripts/V13_FreedomRCandidates/v13cfg.py에서 아래 세 줄만 바꿔. 원본의 CRLF 줄바꿈을 유지하고, 바뀐 부분(diff)을 보여 줘.
     - TRAIN_FOLDS = [42, 1] if SMOKE else list(MF.TRAIN_FOLDS)  →  TRAIN_FOLDS = list(range(200, 232))
     - GATE_FOLDS = [42, 1] if SMOKE else [42, 1, 2]  →  GATE_FOLDS = [200, 201, 202]
     - P_SUBS = [16] if SMOKE else list(range(16, 24))  →  P_SUBS = list(range(240, 248))
   - 판정 결과와 평가 기준 파일을 3차 실행 폴더로 복사해:
     - W/dm_v13b/outputs/V13/decision.json → W/dm_v13c/outputs/V13/decision.json
     - W/dm_v13b/outputs/V13/folds/o42_Beval_v12.pkl, o42_Beval_v13.pkl → W/dm_v13c/outputs/V13/folds/
   - W/start_v13c.sh가 있는지, bash -n으로 문법이 맞는지 확인해.

4. 컨테이너 교체: 지금 gpu-cuda는 2차 실행(start_v13b.sh)이 끝나고 sleep 중이야. docker inspect로 명령이 start_v13b.sh인지 확인한 뒤 docker stop gpu-cuda, docker rm gpu-cuda (/shared_dir 파일은 그대로 남아).

5. 3차 실행 띄우기: cd ~/docker && nohup ./run.sh bash /shared_dir/gnoesj_v13_node/start_v13c.sh > /dev/null 2>&1 &
   - 띄운 뒤 컨테이너 이름·ID, docker inspect의 명령이 start_v13c.sh인지, W/result_c/main.txt 첫 줄, 시작 시각, 예상 종료 시각을 알려 줘.
   - 단계: prep_embeddings → build_gate(fold 200~202) → build_rest(fold 203~231, P 240~247, test) → final → mix. 판정 단계는 건너뛰어 (1차에서 끝남).
   - 결과는 W/result_c/(v13c_ranks100.pkl, 제출 CSV, logs)에 모여.

지켜야 할 것: 위 2단계의 폴더 하나 말고는 아무것도 지우지 마. 대회 규칙(W/대회규칙.md)은 그대로 적용돼. 오류가 나면 해당 로그 마지막 30줄을 보여 주고 내 확인을 받아.
