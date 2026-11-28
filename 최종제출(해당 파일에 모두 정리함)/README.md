# 최종 제출 (LB 0.08604)

Kaggle에 낸 최종 제출 파일과 그 파일을 만드는 데 쓴 코드만 모은 폴더입니다. 실험 과정의 다른 버전과 기록은 각자의 개인 브랜치에 있습니다.

최종 제출은 두 추천 시스템의 순위를 순위 역수 결합(RRF)으로 합친 것입니다. 두 시스템 모두 "후보 생성 → 특징 계산 → 랭커 학습"의 2단계 구조입니다.

| 순서 | 구성 | 만드는 것 | LB |
|---|---|---|---|
| 1 | 주 시스템 (V13, FREEDOM-R 후보 추가) | 사용자별 상위 100 순위 (`outputs/V13/v13_ranks100.pkl`) | 단독 0.08535 |
| 2 | 리뷰 선호 시스템 (v3) | 사용자별 상위 20 CSV | 단독 0.08490 |
| 3 | 두 시스템 결합 (RRF, 리뷰 선호 비중 0.9) | 최종 제출 CSV | **0.08604** (2026-11-28 기준 26팀 중 3위) |

## 폴더 구조

```
최종제출(해당 파일에 모두 정리함)/
├── 제출파일/최종제출_LB0.08604.csv     Kaggle에 낸 최종 제출 파일 (원래 이름 1128_1001_kwonyeonghun_V13pair_ens_v3w0.9_rrf60.csv)
├── requirements.txt                   실행 환경
├── 공통모듈/                           두 시스템이 함께 쓰는 기본 모델
│   ├── base_features.py               1차 후보(RP3beta ∪ EASE)와 기본 특징
│   ├── ease_base.py, ease_fast.py     EASE (기본판, GPU 가속판)
│   ├── mf_models.py                   BPR-MF, iALS
│   ├── rp3beta.py                     RP3beta
│   └── gpu_ops.py                     GPU 계산 모음 (GPU가 없으면 CPU로 전환)
├── 1_주시스템/
│   ├── run_main_system.py             전체 실행: 아래 1~5단계를 차례로 실행
│   ├── step1_prepare_embeddings.py    상품·리뷰 텍스트 임베딩 (bge-small, Qwen3-Embedding-4B)
│   ├── step2_build_folds.py           fold별 후보·특징 파일
│   ├── step2_build_folds_low_ram.py   같은 파일을 RAM을 덜 쓰며 만드는 판
│   ├── step3_local_validation.py      로컬 검증, XGBoost·신경망 혼합 비중 결정
│   ├── step4_train_final.py           최종 학습과 test 예측
│   ├── step5_blend_predict.py         혼합, 상위 100 순위와 단독 제출 CSV 저장
│   ├── pipeline_config.py             설정·경로
│   ├── candidate_sources.py           후보 출처 (기존 17개 + L3AE-Qwen 상위 100 + FREEDOM-R 상위 50)
│   ├── features.py                    후보·특징 계산
│   ├── ranker.py                      랭커 공통 함수 (학습 행렬, 예측, 분위 매핑, 혼합)
│   ├── multifold_training.py          학습 fold 32개로 랭커 학습·예측
│   ├── mlp_ranker.py                  신경망(MLP) 랭커
│   ├── freedom_model.py               FREEDOM (상품 그래프 추천)
│   ├── review_graph.py                리뷰 텍스트 상품 그래프 (FREEDOM-R)
│   ├── l3ae_model.py                  L3AE (텍스트 의미 정규화를 넣은 EASE)
│   └── qwen_embedding.py              Qwen3-Embedding-4B 상품 임베딩
├── 2_리뷰선호시스템/
│   ├── run_review_system.py           전체 실행 (리뷰 긍·부정 의미 특징, 순서 특징, 랭커 4종 혼합)
│   ├── review_base_pipeline.py        기반 파이프라인 (fold 16개, FREEDOM 특징, XGBoost·MLP, Q·P 예측)
│   ├── review_features.py             리뷰 TF-IDF·의미 특징, SimpleX 후보 등 확장 특징
│   ├── review_models.py               SimpleX, DCN-V2, MLP, CatBoost 구성 요소
│   ├── features.py, ranker.py         V9 기반 후보·특징과 랭커 공통 함수
│   ├── source_features.py             후보 출처·순위 요약 특징
│   ├── freedom_model.py               FREEDOM 모델
│   ├── freedom_feature.py             FREEDOM 점수 특징
│   ├── fold16_data.py                 fold 16개 학습 데이터
│   ├── fold16_training.py             fold 16개 랭커 학습
│   ├── ranker_blend.py                XGBoost·CatBoost·MLP 랭커 결합
│   ├── local_eval.py                  로컬 검증 공통 함수
│   └── candidate_eval.py              후보 평가 함수
└── 3_두시스템결합/
    └── combine_two_systems.py         두 시스템 결합 → 최종 제출 CSV
```

## 실행 순서

**0. 준비**

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU에 맞는 CUDA 빌드 (예: RTX 50 시리즈)
pip install -r "최종제출(해당 파일에 모두 정리함)/requirements.txt"
```

- 대회 데이터(train.csv, test.csv, item_meta.jsonl, train_reviews.jsonl)는 들어 있지 않습니다. Kaggle에서 받아 `data/ssu-data-science-amazon-top-k-recommendation/`에 두거나, 환경 변수 `DATA_DIR`로 위치를 지정합니다.
- 모든 명령은 `src/`와 이 폴더가 함께 있는 맨 위 폴더(저장소 루트)에서 실행합니다. 중간 결과는 `outputs/`, 제출 CSV는 `submissions/`에 저장됩니다.
- 두 시스템 모두 GPU가 필요합니다. 중간에 끊기면 같은 명령을 다시 실행하면 끝난 부분은 건너뛰고 이어서 합니다.

**1. 주 시스템** (약 13~19시간)

```bash
python "최종제출(해당 파일에 모두 정리함)/1_주시스템/run_main_system.py" --smoke   # 먼저 작은 규모로 흐름 점검 (약 20분)
python "최종제출(해당 파일에 모두 정리함)/1_주시스템/run_main_system.py"           # 본 실행
```

- 결과: `outputs/V13/v13_ranks100.pkl` (3단계에 넣는 사용자별 상위 100 순위)와 단독 제출 CSV `submissions/<MMDD_HHMM>_kwonyeonghun_V13_frrcand_mlp<w>_w0.5.csv` (w는 로컬 검증 단계에서 정한 신경망 비중).
- RAM 32GB PC에서 나머지 fold를 만드는 단계(build_rest)의 메모리가 부족하면, 그 단계를 `python "최종제출(해당 파일에 모두 정리함)/1_주시스템/step2_build_folds_low_ram.py" --stage rest`로 만든 뒤 `run_main_system.py --from local`로 이어 갑니다. 만들어지는 파일은 같습니다.
- 두 번째 실행 (선택): 최종 제출은 주 시스템을 다른 PC에서 한 번 더 돌린 결과까지 평균했습니다. 같은 PC에서 하려면 `outputs/V13`을 다른 이름(예: `outputs/V13_run1`)으로 옮긴 뒤 본 실행 명령을 다시 실행합니다. 옮기지 않고 다시 실행하면 끝난 단계를 건너뛰어 첫 실행 결과가 그대로 나옵니다.

**2. 리뷰 선호 시스템** (빈 캐시 기준 약 20~40시간)

```bash
OPENBLAS_NUM_THREADS=1 python -u "최종제출(해당 파일에 모두 정리함)/2_리뷰선호시스템/run_review_system.py" \
  --mode all --blend-step 0.05 --simplex-epochs 40 --dcn-epochs 6 --user-chunk 1000 --seeds 42 43 44
```

- 결과: `submissions/<MMDD_HHMM>_zobbo0408_interacted_ranker_v3.csv` (상위 20, LB 0.08490).
- 랭커 혼합은 XGBoost 0.30 + MLP 0.55 + DCN-V2 0.10 + CatBoost 0.05로 정해졌습니다 (로컬 Recall@20 0.08575). RAM이 31GB 안팎이면 `--user-chunk 1000` 이하를 씁니다.

**3. 두 시스템 결합** (1분 안쪽)

```bash
python "최종제출(해당 파일에 모두 정리함)/3_두시스템결합/combine_two_systems.py" \
  --runs outputs/V13/v13_ranks100.pkl outputs/V13_run1/v13_ranks100.pkl \
  --v3 submissions/<MMDD_HHMM>_zobbo0408_interacted_ranker_v3.csv --w3 0.9
```

- 결과: `submissions/<MMDD_HHMM>_V13pair_ens_v3w0.9_rrf60.csv` (최종 제출 파일). 주 시스템 실행을 하나만 넣으면(`--runs outputs/V13/v13_ranks100.pkl`) 파일 이름이 `..._V13_ens_v3w0.9_rrf60.csv`가 됩니다.
- 주 시스템 실행들은 순위 점수 Σ 1/(60 + 순위)로 평균합니다. 그 결과와 리뷰 선호 목록을 `score = 0.9/(60 + 리뷰 선호 순위) + 1/(60 + 주 시스템 순위)`로 합쳐 상위 20을 고릅니다. 목록에 없는 상품은 리뷰 선호 순위 30, 주 시스템 순위 700으로 둡니다.

## 재현에 대해

- 처음부터 다시 실행하면 GPU 계산이 실행마다 조금씩 달라서, 결과가 `제출파일/최종제출_LB0.08604.csv`와 바이트까지 같지는 않습니다. 같은 코드로 두 PC에서 돌린 주 시스템 결과는 사용자별 상위 20개 중 평균 18.07개가 겹쳤고, 점수는 거의 같았습니다 (실행 하나 + 리뷰 선호 시스템 LB 0.08603, 두 실행 평균 LB 0.08604).
- 최종 제출 때 실제로 쓴 중간 결과(주 시스템 실행 2개, 리뷰 선호 시스템 CSV)를 3단계에 넣으면 `제출파일/최종제출_LB0.08604.csv`와 바이트까지 같은 파일이 나오는 것을 확인했습니다.
