# V13 FREEDOM-R 재현 실행기

## 목적

- 권영훈 브랜치의 V13 패키지를 수정하지 않고 고정 커밋 `eabf76e`에서 재현한다.
- 현재 `zobbo0408` 작업 폴더와 캐시가 섞이지 않도록 별도 worktree를 사용한다.
- 작은 스모크 테스트, 3-fold V12/V13 비교, 전체 실행을 분리해 불필요한 장시간 실행을 방지한다.

## 구성

- 원본 V13: `/home/chan/DataScience/DataMining_TeamProject_v13`
- 실행기: `scripts/zobbo0408_v13_reproduction.py`
- 데이터: `/home/chan/DataScience/ssu-data-science-amazon-top-k-recommendation`
- 원본 커밋: `eabf76e9e4bbd0a55f84c47b53fc19040c3be235`

실행기는 원본 커밋, 데이터 5개, 필수 패키지, CUDA GPU와 남은 디스크를 검사한다. 원본 알고리즘은 변경하지 않는다.

## 실행 단계

1. `--mode smoke`: 300명과 작은 fold로 전체 흐름만 검사한다. 약 10~20분, 최소 10GiB가 필요하다.
2. `--mode gate`: Qwen3-Embedding-4B와 정확한 FREEDOM-R을 사용해 fold 42·1·2에서 V12와 V13을 비교한다. 약 1~2시간, 최소 40GiB가 필요하다.
3. `--mode full`: gate가 상대 개선 `+0.6%`를 넘었을 때 나머지 29개 학습 fold, 8개 P fold, 최종 Q/P 예측과 제출 CSV를 생성한다. 약 15~18시간, 최소 150GiB가 필요하다.

## 현재 환경 확인

- RTX 3060 12GiB: 원본 권장 16GiB보다 작아 여유가 적다. 메모리 단편화 완화 설정을 적용했다.
- RAM 31GiB: 원본 최소 조건과 거의 같다.
- 전체 실행 시작 시 여유 디스크 157.8GiB로 원본의 150GiB 조건을 충족했다.
- `build_rest` 완료 후 재개 시에는 57.8GiB가 남았고, 재개 전용 35GiB 조건으로 local 검증을 수행했다.
- Python 패키지는 원본 요구 버전과 일치한다.

## 판정

- gate 결과는 별도 worktree의 `outputs/V13/gate.json`에 저장된다.
- `V13 Recall@20 / V12 Recall@20 - 1 >= 0.006`일 때만 전체 실행을 권장한다.
- gate 미달이면 제출 파일을 만들지 않고 V13을 중단한다.

## RTX 3060 메모리 절약 수정

- 32-fold local XGBoost가 일반 `QuantileDMatrix`에서 약 16GB 이상의 VRAM을 요구해 12GB RTX 3060에서 중단됐다.
- `ranker.py::dmat_stream`과 `final13.py::xgb_stream`을 CUDA 배치 기반 `ExtMemQuantileDMatrix`로 바꿨다.
- fold 하나씩 CUDA 텐서로 전달하고 양자화 페이지는 host RAM에 저장한다. 행, 특징, label, max_bin, seed와 XGBoost 파라미터는 바꾸지 않았다.
- XGBoost CUDA 입력 변환을 위해 `cupy-cuda12x==14.2.0`을 설치했다.
- 5만 행·104개 특징, XGBoost 2트리 실제 학습 검사를 통과했다.
- `build_rest`가 완성돼 있으면 실행기가 이를 감지해 디스크 최소 조건을 35GiB로 낮추고 `local` 단계부터 이어서 실행한다.
- 수정 내용은 `patches/zobbo0408_v13_extmem.patch`에 저장했다. 실행기는 고정 V13 worktree에 패치가 없을 때 충돌 여부를 검사한 뒤 자동 적용한다.

## 실행 결과

### 3-fold 사전 검증

- 기존 V12 Recall@20: `0.07989`
- FREEDOM-R 후보·특징을 추가한 V13 Recall@20: `0.08108`
- 절대 개선: `+0.00119`
- 상대 개선: `+1.49%`
- 95% 신뢰구간: `[-0.00007, +0.00248]`
- 사전 기준 `+0.6%`를 통과해 나머지 fold 생성과 전체 로컬 검증을 진행했다.

3-fold에서는 FREEDOM-R이 기존 후보 밖의 정답을 추가하면서 후보 안 정답 비율을 `29.6%`에서 `30.4%`로 높였다. 따라서 FREEDOM-R의 신규 후보 발굴 능력은 확인됐다.

### 32-fold 전체 로컬 검증

| 구성 | XGBoost 단독 | MLP 단독 | 혼합 탐색 최고 | fold 교차 선택 |
|---|---:|---:|---:|---:|
| 기존 V12 | 0.08180 | 0.08343 | 0.08452 | 0.08452 |
| FREEDOM-R V13 | 0.08408 | 0.08435 | 0.08456 | 0.08415 |

- 최종 비교: `0.08452 → 0.08415`
- 절대 변화: `-0.00037`
- 상대 변화: `-0.44%`
- 95% 신뢰구간: `[-0.00165, +0.00085]`
- `P(차이≤0)=0.730`, 최종 판정 `go=False`

V13은 XGBoost 단독 점수와 전체 데이터에서 탐색한 최고 혼합 점수는 높였다. 그러나 fold마다 선택된 XGBoost·MLP 혼합 비중이 달라 교차 선택 성능이 불안정했다. 즉 신규 정답 후보는 늘었지만 최종 랭커가 이를 모든 fold에서 일관되게 Top-20에 배치하지 못했다.

## 최종 판단

- FREEDOM-R은 후보 Recall 상한을 높이는 후보 생성기로는 가치가 있었다.
- 전체 32-fold 검증에서는 기존 V12 대비 안정적인 개선이 확인되지 않았다.
- 사전에 정한 중단 기준에 따라 약 5.5시간이 필요한 `final → mix → ens` 단계를 실행하지 않았다.
- 따라서 이번 실행에서는 제출 CSV가 생성되지 않았으며 V13을 최종 제출 모델로 채택하지 않았다.
- 향후에는 FREEDOM-R 신규 후보만 기존의 검증된 랭커에 제한적으로 공급하거나, 출처별 정밀도와 사용자 이력 길이를 이용한 동적 가중치를 별도로 검증할 필요가 있다.

## 관련 로그

- `outputs/feature5_logs/73_v13_reproduction_smoke.log`: 작은 표본의 전체 실행 흐름 확인
- `outputs/feature5_logs/74_v13_reproduction_gate.log`: 3-fold V12/V13 후보 비교
- `outputs/feature5_logs/75_v13_reproduction_full.log`: 나머지 fold 생성 및 최초 local 실행 오류
- `outputs/feature5_logs/76_v13_extmem_resume.log`: 외부 메모리 방식으로 local 단계 재개 및 최종 판정
