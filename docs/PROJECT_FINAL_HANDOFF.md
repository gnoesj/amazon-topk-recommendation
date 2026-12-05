# Amazon Top-K Recommendation 프로젝트 최종 인수인계

## 1. 문서 목적

이 문서는 2026년 SSU Data Science Amazon Top-K Recommendation 팀 프로젝트 종료 후 다음 내용을 다시 확인할 수 있도록 정리한 최종 기록이다.

- 문제와 데이터 구조
- 박준영(`zobbo0408`) 브랜치의 모델 발전 과정
- 채택·실패 실험과 실제 점수
- 팀 모델과의 결합 및 V13 재현 결과
- 최종 산출물과 재현에 필요한 파일
- 대회 종료 후 디스크 정리 기준

대회 데이터는 재배포할 수 없으므로 원본 데이터, 체크포인트, 예측 파일은 GitHub에 올리지 않는다.

## 2. 문제와 데이터

| 항목 | 내용 |
|---|---|
| 목표 | 사용자 36,043명에게 미관측 상품 20개 추천 |
| 아이템 | 19,547개 |
| 학습 상호작용 | 615,942건 |
| 평가 | 전체 합산 Recall@20 |
| 데이터 | `train.csv`, `test.csv`, `item_meta.jsonl`, `train_reviews.jsonl` |
| 제약 | 외부 데이터 금지, 제공된 메타데이터에 공개 사전학습 모델 적용은 허용 |

공식 평가는 사용자별 Recall 평균이 아니라 `전체 적중 수 / 전체 정답 수`인 micro Recall@20이다. 학습 이력에 이미 존재하는 상품은 추천에서 제외한다.

## 3. 실행 환경

| 항목 | 내용 |
|---|---|
| 데스크톱 | Ubuntu 24.04, RTX 3060 12GB, RAM 약 31GB |
| 접속 | Windows PowerShell에서 `ssh linux-codex` |
| 저장소 | `/home/chan/DataScience/DataMining_TeamProject` |
| 원본 데이터 | `/home/chan/DataScience/ssu-data-science-amazon-top-k-recommendation` |
| 가상환경 | `/home/chan/.venvs/datamining-team` |
| 개인 브랜치 | `zobbo0408` |

RAM이 부족해 여러 차례 OOM이 발생했다. 이후 사용자 단위 chunk 처리, fold별 순차 처리, XGBoost 외부 메모리 방식을 적용했다.

## 4. 모델 발전 과정

### 4.1 단일 모델 탐색

초기에는 각 방법의 독립 성능과 상호 보완 가능성을 확인했다.

| 모델 | 주요 역할 | 대표 로컬 Recall@20 |
|---|---|---:|
| Popularity | 파이프라인 검증 | 0.02272 |
| BPR-MF | 잠재요인 협업 필터링 | 낮은 0.04대 |
| LightGCN | 사용자-아이템 그래프 전파 | 0.03975 |
| RP3beta | 그래프 랜덤워크 후보 | 0.04883 |
| Content-TFIDF | 제목·설명 기반 콘텐츠 점수 | 0.02981 |
| BM25 ItemKNN | 상품 공소비 기반 이웃 | 0.04761 |
| ALS | 암묵적 피드백 행렬분해 | 0.04064 |
| Mult-VAE | 사용자 이력 복원 | 0.03704 |
| LowRank-EASE | 선형 아이템 관계 | 0.04810 |
| UserKNN | 유사 사용자 기반 후보 | 0.04464 |

단일 모델 점수만으로는 한계가 있었지만 모델마다 맞히는 상품이 달라 후보 생성기와 앙상블 구성 요소로 활용했다.

### 4.2 초기 하이브리드와 재랭커

- 협업 필터링, Ordering Artifact, 인기 점수를 결합했다.
- Content-TFIDF를 추가하면서 로컬 점수가 0.06564까지 상승했다.
- ALS와 SLIM은 소폭 보완했지만 BM25와 Mult-VAE의 단순 점수 혼합은 효과가 거의 없었다.
- 후보 약 200개를 만들고 신경망 또는 LambdaMART로 Top-20을 다시 정렬했다.
- Enhanced Reranker는 EASE와 UserKNN 후보·특징을 추가해 로컬 약 0.07129까지 상승했다.

이 단계에서 병목은 후보 생성뿐 아니라 후보 중 실제 정답을 Top-20으로 올리는 랭커임을 확인했다.

### 4.3 Integrated Ranker 계열

팀원 권영훈의 V8 계열 구조를 참고해 다음 파이프라인을 재구성했다.

1. 여러 협업·콘텐츠 모델로 후보 생성
2. 모델 점수, 사용자 내 순위, 출처, 메타데이터 특징 생성
3. 여러 fold에서 랭커 학습
4. XGBoost·MLP 등 랭커 혼합
5. Q/P 예측 혼합과 제출 생성

초기 Integrated Ranker 제출은 리더보드 **0.08091**이었다. 대규모 후보 테이블 생성으로 메모리와 디스크 사용량이 급증했으며, 결과가 기존 팀 구조와 크게 다르지 않은 반복 계산도 발견했다.

### 4.4 Interacted Ranker v2

- 팀원 최상윤의 최신 랭커 구조를 재사용하되 박준영의 후보·특징 파이프라인에 맞게 변경했다.
- 전체 후보를 활용하고 랭커 예측과 혼합을 강화했다.
- 로컬 Recall@20은 약 **0.08351**, 리더보드 점수는 **0.08342**였다.

### 4.5 Interacted Ranker v3 — 개인 최고 핵심 모델

v3는 v2에서 다음을 확장했다.

#### 후보 생성

- RP3beta, EASE, BPR, LSA, 전이 점수, GF-CF, iALS
- ItemKNN, UserKNN, same-day, Ordering, Mult-VAE
- FREEDOM Top-50과 SimpleX Top-50 신규 후보
- 효과가 낮았던 LightGCN 제거

#### 특징

- 각 모델 점수, 사용자 내 rank, 정규화 점수, 후보 출처
- 상품 제목·설명·특징의 Review-TFIDF
- 4~5점 긍정 이력과 1~2점 부정 이력의 의미 프로필
- verified purchase 및 helpful vote 가중치
- 브랜드·카테고리·가격·평점 선호 일치도
- SimpleX 점수·순위·출처 특징

#### Ordering Artifact

- 리뷰 파일에서 가까운 이전·다음 사용자를 분리
- window 1·3·5·10·30·100
- 거리 감쇠, 반복 등장 수, window별 순위, 공통 소비량
- 대회에서만 허용된 데이터 저장 순서 특성이므로 일반화 한계를 보고서에 명시

#### 학습과 랭커

- 실제 상호작용 분할 32개로 학습
- XGBoost, MLP, DCN-V2, CatBoost 혼합
- 최적 고정 비중: XGBoost 0.30 + MLP 0.55 + DCN-V2 0.10 + CatBoost 0.05
- 사용자별 동적 혼합은 고정 혼합보다 낮아 미채택

#### 결과

| 항목 | 결과 |
|---|---:|
| 로컬 Recall@20 | **0.08575** |
| Kaggle Recall@20 | **0.08490** |
| v2 대비 리더보드 개선 | +0.00148 |
| 후보 전체 상한 | 0.30008 |

FREEDOM과 SimpleX 신규 후보는 후보 상한을 0.28504에서 0.30008로 높였다. 다만 최종 Recall과 후보 상한 차이가 커 이후 병목은 재정렬임을 확인했다.

### 4.6 v4

- Ordering 후보를 방향·거리별로 강화했다.
- Mult-VAE와 RecVAE, 이미지 포함 FREEDOM, listwise 스태커를 실험했다.
- 후보 상한은 올랐지만 랭커가 신규 후보를 안정적으로 Top-20에 배치하지 못했다.
- 리더보드 점수: **0.08463**

v3보다 낮았으므로 최종 핵심 모델로 채택하지 않았다.

### 4.7 v5와 v6 — 실패 실험

v5에서는 전체 A/B OOF, 후보군별 전문가 랭커, DIN 방식 후보-이력 비교, 2단계 hard negative mining, Top-100 문맥 재랭커를 시도했다.

- 학습 표본과 실제 전체 후보 분포가 달랐다.
- hard negative 비율과 재랭커 점수 스케일이 기존 후보 분포와 맞지 않았다.
- 모델이 대부분의 정답 후보를 아래로 밀어 로컬 점수가 약 0.008대로 붕괴했다.
- 초기에는 함수명 불일치(`_base_fold_embedding`)로 장시간 실행 후 오류가 발생했다.

v6는 분포 일치와 안전장치를 추가했으나 사전검사 점수가 약 0.00088로 나타나 종료했다. 두 버전은 실패 원인 분석용 코드이며 최종 모델로 사용하지 않는다.

### 4.8 v7

- Sean 계열에서 성능을 무너뜨린 재랭커 변경을 제거했다.
- v3 구조를 기준으로 보수적인 후보·혼합 개선을 적용했다.
- 리더보드 점수: **0.08457**

v3보다 낮아 채택하지 않았다.

## 5. 팀 모델 결합

권영훈 V12 Top-100과 박준영 v3 Top-100을 z-score 또는 RRF 방식으로 결합했다.

- 제출 `1127_1022_zobbo0408_v12_v3_top100_z_v121_v31.csv`
- 리더보드 Recall@20: **0.08560**

이는 박준영 단독 모델보다 높았고, 두 시스템의 오류가 완전히 같지 않음을 보여준다. 다만 무작정 여러 모델을 섞으면 점수가 떨어질 수 있어 검증된 Top-100 순위와 제한된 비중만 사용했다.

## 6. V13 FREEDOM-R 재현

권영훈의 V13 FREEDOM-R을 고정 커밋 `eabf76e`에서 별도 작업 사본으로 재현했다.

### 3-fold 사전 검증

| 구성 | Recall@20 |
|---|---:|
| V12 | 0.07989 |
| V13 FREEDOM-R | 0.08108 |

신규 후보의 상한은 증가해 전체 32-fold 검증으로 확장했다.

### 32-fold 전체 검증

| 구성 | 혼합 탐색 최고 | fold 교차 선택 |
|---|---:|---:|
| V12 | 0.08452 | **0.08452** |
| V13 | 0.08456 | 0.08415 |

FREEDOM-R은 후보 생성기로는 유효했지만 fold마다 최적 혼합이 불안정했다. 사전에 정한 중단 기준에 따라 최종 제출 학습은 실행하지 않았다.

## 7. 주요 교훈

1. 후보 상한 증가가 실제 Recall@20 증가를 보장하지 않는다.
2. 랭커 학습 표본과 실제 후보 분포가 다르면 성능이 크게 붕괴할 수 있다.
3. 단일 모델의 높은 점수보다 서로 다른 오류를 갖는 모델의 제한적 결합이 유리하다.
4. 로컬 검증과 Kaggle 점수는 완전히 일치하지 않으므로 둘을 함께 기록해야 한다.
5. Q/P 비율을 로컬에서 과도하게 맞추면 리더보드 일반화가 악화될 수 있다.
6. Ordering Artifact는 독립성이 높지만 다른 데이터셋에 일반화되지 않는다.
7. 대규모 fold 캐시는 실행 시간을 줄이지만 디스크를 매우 많이 사용한다.
8. 장시간 실행 전 함수 존재, checkpoint 경로, 작은 표본 실행, 메모리 상한을 반드시 검사해야 한다.

## 8. 핵심 산출물

### 원격 데스크톱

| 경로 | 의미 | 보존 판단 |
|---|---|---|
| `/home/chan/DataScience/ssu-data-science-amazon-top-k-recommendation` | 원본 대회 데이터 | 유지 |
| `outputs/zobbo0408_interacted_ranker_v3/models` | v3 랭커 체크포인트 | 유지 |
| `outputs/zobbo0408_interacted_ranker_v3/simplex` | v3 SimpleX fold 체크포인트 | 재현 필요 시 유지 |
| `outputs/zobbo0408_interacted_ranker_v3/qmap_reference.pkl` | v3 Q-map | 재현 필요 시 유지 |
| `outputs/zobbo0408_interacted_ranker_v3/predictions` | Q/P 예측 | 재현 필요 시 유지 |
| `outputs/zobbo0408_interacted_ranker_v3/validation_exports/local_pred_fold42.npz` | 팀 분석용 v3 검증 예측 | 노트북 복사본 확인 후 원격 정리 가능 |
| `submissions/1120_1839_zobbo0408_interacted_ranker_v3.csv` | v3 제출 | 유지 |
| `DataMining_TeamProject_v13/outputs/V13/folds` | V13 32-fold 중간 캐시 | 대회 종료 후 삭제 가능 |

### 노트북 복사본

| 경로 | 의미 |
|---|---|
| `V3_fold42_B1_검증예측/local_pred_fold42.npz` | fold 42 B1 검증 예측 |
| `V3_fold42_B1_검증예측/blend_policy.json` | v3 최종 혼합 정책 |
| `V3_fold42_B1_검증예측/76_v3_local_pred_fold42.log` | 내보내기 검증 로그 |
| `V3_Top100/` | v3 Top-100 점수와 순위 파일 |

## 9. 디스크 현황과 정리 기준

2026-12-05 확인 기준:

| 항목 | 용량 |
|---|---:|
| 전체 디스크 | 606GB |
| 사용 | 518GB |
| 여유 | 57GB |
| `DataScience` 전체 | 122GB |
| 메인 저장소 | 6.0GB |
| 별도 V13 작업 사본 | 116GB |
| V13 fold 캐시 | 114GB |
| v3 핵심 outputs | 5.3GB |
| pip 캐시 | 11GB |
| uv 캐시 | 20GB |
| Hugging Face 캐시 | 29GB |
| 가상환경 | 7.5GB |

### 삭제해도 되는 항목

- 대회가 종료됐으므로 `DataMining_TeamProject_v13/outputs/V13/folds` 114GB
- V13 재현을 다시 하지 않는다면 별도 `DataMining_TeamProject_v13` 작업 사본 전체
- pip·uv 설치 캐시 31GB
- Hugging Face 모델을 다시 사용하지 않는다면 관련 캐시 29GB
- `catboost_info/`, 임시 로그, 실패 실험의 중간 캐시
- 노트북의 `tmp/` 및 중복 Top-100 형식 파일

### 유지 권장 항목

- Git 저장소와 최종 보고서
- 원본 대회 데이터 또는 최소한 Kaggle에서 다시 받을 수 있는 위치 기록
- v3 최종 제출 CSV, 혼합 정책, 검증 예측
- v3 랭커 체크포인트와 핵심 Q/P 예측 중 재현에 필요한 세트
- 이 문서와 `EXPERIMENTS.md`

## 10. Git 상태 주의

2026-12-05 확인 당시 `zobbo0408` 작업 폴더에는 수정·미추적 파일이 남아 있다. 기존 사용자 작업이므로 정리 과정에서 임의 삭제하거나 덮어쓰지 않는다.

- 수정: v3 문서와 일부 ranker 스크립트
- 미추적: v6/v7, Top-100 fusion, v3 분석·내보내기 스크립트, `catboost_info/`

대용량 `outputs/`, 원본 데이터, 제출 예측 파일은 Git에 커밋하지 않는다.

## 11. 최종 요약

- 개인 핵심 모델: **Interacted Ranker v3**
- v3 결과: 로컬 **0.08575**, Kaggle **0.08490**
- 팀 모델과 v3 Top-100 결합 결과: Kaggle **0.08560**
- v4·v7은 후보와 특징을 늘렸지만 v3보다 낮았다.
- v5·v6은 재랭커 표본과 실제 후보 분포 불일치로 실패했다.
- V13 FREEDOM-R은 후보 상한을 높였지만 전체 fold에서 안정적인 개선을 만들지 못했다.
- 프로젝트 종료 후 가장 큰 정리 대상은 V13 fold 캐시 **114GB**다.
