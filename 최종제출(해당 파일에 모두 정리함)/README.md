# 최종 제출 (LB 0.08627)

이 폴더에는 Kaggle에 낸 최종 제출 파일과, 그 파일을 만드는 데 쓴 코드만 모았습니다. 실험 과정의 다른 버전과 기록은 각자의 개인 브랜치에 있습니다.

최종 제출은 추천 시스템 세 개를 합친 것입니다. 세 시스템 모두 "후보 생성 → 특징 계산 → 랭커 학습"의 2단계 구조입니다.

1. 주 시스템 A와 B의 test 점수에 15-core 보정을 적용합니다.
2. 두 시스템의 순위를 평균합니다.
3. 그 결과를 리뷰 선호 시스템과 순위 역수 결합(RRF)으로 합칩니다.

| 순서 | 구성 | 만드는 것 | LB |
|---|---|---|---|
| 1 | 주 시스템 A (실험 이름 V13): FREEDOM-R 후보 추가, 랭커는 XGBoost + MLP | `outputs/V13/`의 test 예측 | 단독 0.08535 |
| 2 | 주 시스템 B (실험 이름 V14): A에 FREEDOM-R 3회 평균 후보를 더하고, 랭커를 순위 학습 XGBoost + MLP로 바꿈 | `outputs/V14/`의 test 점수 | — |
| 3 | 리뷰 선호 시스템 | 사용자별 상위 20 CSV | 단독 0.08490 |
| 4 | 15-core 보정 → A·B 순위 평균 → 리뷰 선호와 RRF | 최종 제출 CSV | **0.08627** |

4단계에서 시스템 하나만 리뷰 선호 시스템과 합치면 A 0.08609, B 0.08606입니다. 두 시스템은 후보 풀과 랭커가 달라 서로 다르게 틀립니다. 그래서 두 순위를 평균하면 0.08627로 오릅니다.

## 폴더 구조

```
최종제출(해당 파일에 모두 정리함)/
├── 제출파일/최종제출_LB0.08627.csv     Kaggle에 낸 최종 제출 파일 (원래 이름 1130_1610_kwonyeonghun_V13rankpair_kcore_b0.5_ens_v3w0.9_rrf60.csv)
├── requirements.txt                   실행 환경
├── 공통모듈/                           세 시스템이 함께 쓰는 기본 모델
│   ├── base_features.py               1차 후보(RP3beta ∪ EASE)와 기본 특징
│   ├── ease_base.py, ease_fast.py     EASE (기본판, GPU 가속판)
│   ├── mf_models.py                   BPR-MF, iALS
│   ├── rp3beta.py                     RP3beta
│   └── gpu_ops.py                     GPU 계산 모음 (GPU가 없으면 CPU로 전환)
├── 1_주시스템A/
│   ├── run_main_system.py             전체 실행: 아래 1~5단계를 차례로 실행
│   ├── step1_prepare_embeddings.py    상품·리뷰 텍스트 임베딩 (bge-small, Qwen3-Embedding-4B)
│   ├── step2_build_folds.py           fold별 후보·특징 파일
│   ├── step2_build_folds_low_ram.py   같은 파일을 RAM을 덜 쓰며 만드는 판
│   ├── step3_local_validation.py      로컬 검증, XGBoost·신경망 혼합 비중 결정
│   ├── step4_train_final.py           최종 학습과 test 예측
│   ├── step5_blend_predict.py         혼합, 상위 100 순위와 단독 제출 CSV 저장
│   ├── pipeline_config.py             설정·경로 (결과 폴더 outputs/V13)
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
├── 3_주시스템B_순위학습/
│   ├── run_main_system_b.py           전체 실행: 아래 1~7단계를 차례로 실행
│   ├── step1~5, 나머지 .py            1_주시스템A와 같은 파일에 [V14] 표시 변경만 더함
│   │                                  (pipeline_config.py: 결과 폴더 outputs/V14, FREEDOM-R 시드 1·2 추가;
│   │                                   candidate_sources.py: FREEDOM-R 3회 평균 상위 100 후보와 특징 s_fra·fra_rank)
│   ├── step6_rank_local.py            순위 학습 XGBoost(rank:ndcg@20) 로컬 확인: 트리 수, MLP 혼합 비중
│   └── step7_rank_final.py            순위 학습 XGBoost 최종 학습, 확률 보정(Platt), test 점수
└── 4_15core보정과결합/
    ├── estimate_kcore_prior.py        15-core 구조로 상품별 test 등장 수 기대값 추정
    └── rescore_and_combine.py         15-core 보정 → 주 시스템 A·B 순위 평균 → 리뷰 선호와 RRF → 최종 제출 CSV
```

## 실행 순서

**0. 준비**

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU에 맞는 CUDA 빌드 (예: RTX 50 시리즈)
pip install -r "최종제출(해당 파일에 모두 정리함)/requirements.txt"
```

- 대회 데이터(train.csv, test.csv, item_meta.jsonl, train_reviews.jsonl)는 이 폴더에 들어 있지 않습니다. Kaggle에서 받아 `data/ssu-data-science-amazon-top-k-recommendation/`에 두거나, 환경 변수 `DATA_DIR`로 위치를 지정합니다.
- 모든 명령은 저장소 루트(`src/`와 이 폴더가 함께 있는 맨 위 폴더)에서 실행합니다. 중간 결과는 `outputs/`에, 제출 CSV는 `submissions/`에 저장됩니다.
- 세 시스템 모두 GPU가 필요합니다. 중간에 끊기면 같은 명령을 다시 실행하면 됩니다. 끝난 부분은 건너뛰고 이어서 합니다.

**1. 주 시스템 A** (약 13~19시간)

```bash
python "최종제출(해당 파일에 모두 정리함)/1_주시스템A/run_main_system.py" --smoke   # 먼저 작은 규모로 흐름 점검 (약 20분)
python "최종제출(해당 파일에 모두 정리함)/1_주시스템A/run_main_system.py"           # 본 실행
```

- 결과: `outputs/V13/`에 `pred_Q.pkl`, `pred_P16~23.pkl`, `decision.json`, `v13_ranks100.pkl`이 생기고, 단독 제출 CSV `submissions/<MMDD_HHMM>_kwonyeonghun_V13_frrcand_mlp<w>_w0.5.csv`도 저장됩니다.
- RAM 32GB PC에서 나머지 fold를 만드는 단계(build_rest)에 메모리가 부족하면 아래처럼 나눠서 실행합니다. 만들어지는 파일은 같습니다.
  1. `python "최종제출(해당 파일에 모두 정리함)/1_주시스템A/step2_build_folds_low_ram.py" --stage rest`
  2. `python "최종제출(해당 파일에 모두 정리함)/1_주시스템A/run_main_system.py" --from local`

**2. 주 시스템 B** (약 18시간, 주 시스템 A가 끝난 뒤 실행)

```bash
python "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습/run_main_system_b.py" --smoke   # 먼저 작은 규모로 흐름 점검
python "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습/run_main_system_b.py"           # 본 실행
```

- 1~5단계는 주 시스템 A와 같은 흐름입니다. 여기에 FREEDOM-R을 시드 1·2로 두 번 더 학습하고, 시드 0·1·2 점수를 사용자별 z 점수로 더해 상위 100을 후보로 넣습니다. A가 학습한 FREEDOM·FREEDOM-R 임베딩(`outputs/V13/emb`)은 다시 씁니다.
- 6·7단계는 같은 후보와 특징으로 순위 학습 XGBoost(rank:ndcg@20)를 학습합니다. 이 점수를 Platt 보정으로 확률로 바꿉니다. 보정에는 학습에 쓰지 않은 분할 o16을 씁니다.
- 결과: `outputs/V14/`에 `pred_Q_rank.pkl`, `pred_P16~23_rank.pkl`, `rank_calib.json`, `rank_decision.json`이 생깁니다. 1~5단계의 `pred_Q.pkl`과 `pred_P*.pkl`도 함께 있습니다. 4단계 결합에서 쓰는 주 시스템 B 점수는 다음과 같습니다.
  - (1 − w)·σ(a·순위 점수 + b) + w·MLP
  - 실제 실행값: w = 0.3, a = 1.0045, b = −6.5749
- RAM 32GB 기준으로 순위 학습 행렬은 오답 후보를 일부만 씁니다. 6단계는 0.6, 7단계는 0.3입니다. 전부 쓰면 RAM이 98%를 넘습니다.
- 실제 실행에서 3단계 로컬 판정은 B 설정이 A 설정보다 +0.52%로 통과했습니다. 6단계 로컬 판정은 이진 XGBoost + MLP보다 −0.60%였습니다. 미리 정한 기준(−0.5%)을 조금 밑돌았지만, 로컬 검증의 잡음(±1%)보다 작은 차이라 7단계를 진행했습니다. 결과는 LB로 확인했습니다.

**3. 리뷰 선호 시스템** (빈 캐시 기준 약 20~40시간)

```bash
OPENBLAS_NUM_THREADS=1 python -u "최종제출(해당 파일에 모두 정리함)/2_리뷰선호시스템/run_review_system.py" \
  --mode all --blend-step 0.05 --simplex-epochs 40 --dcn-epochs 6 --user-chunk 1000 --seeds 42 43 44
```

- 결과: `submissions/<MMDD_HHMM>_zobbo0408_interacted_ranker_v3.csv` (상위 20, LB 0.08490).
- 랭커 혼합 비중은 XGBoost 0.30 + MLP 0.55 + DCN-V2 0.10 + CatBoost 0.05로 정해졌습니다 (로컬 Recall@20 0.08575). RAM이 31GB 안팎이면 `--user-chunk 1000` 이하를 씁니다.

**4. 15-core 보정과 결합** (약 10분)

```bash
python "최종제출(해당 파일에 모두 정리함)/4_15core보정과결합/estimate_kcore_prior.py"
python "최종제출(해당 파일에 모두 정리함)/4_15core보정과결합/rescore_and_combine.py" \
  --system-dir "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습" --third rank --tag B --save-ranks \
  --v3 submissions/<MMDD_HHMM>_zobbo0408_interacted_ranker_v3.csv
python "최종제출(해당 파일에 모두 정리함)/4_15core보정과결합/rescore_and_combine.py" \
  --system-dir "최종제출(해당 파일에 모두 정리함)/1_주시스템A" --tag A \
  --pair outputs/V14/B_kcore_b0.5_ranks100.pkl --pair-tag B \
  --v3 submissions/<MMDD_HHMM>_zobbo0408_interacted_ranker_v3.csv
```

- 결과: `submissions/<MMDD_HHMM>_A_B_kcore_b0.5_ens_v3w0.9_rrf60.csv`가 최종 제출 파일입니다. 같은 실행에서 시스템 하나 + 리뷰 선호 판도 저장됩니다.

  | 파일 | LB |
  |---|---|
  | `..._A_kcore_...` | 0.08609 |
  | `..._B_kcore_...` | 0.08606 |

- **15-core 보정의 근거:**
  - 전체 데이터는 사용자·상품이 모두 15번 이상 등장하는 15-core입니다. test는 사용자마다 기록의 20%를 떼어 낸 것입니다.
  - 그래서 train에 적게 나온 상품일수록 실제 test에는 랭커가 배운 비례 관계보다 많이 들어 있습니다. train 7번 상품은 약 5배, 10번은 2.3배, 12번은 1.4배입니다.
  - 그래서 점수에 배율 b(c)^0.5를 곱합니다. 주 시스템 A + 리뷰 선호 기준으로 LB는 β 0 → 0.5 → 1에 따라 0.08603 → 0.08609 → 0.08602였습니다.
- **결합 방식:** 두 시스템의 상위 100 순위를 Σ 1/(60 + 순위)로 평균합니다. 상위 100 밖이면 순위 700으로 둡니다. 그 순위와 리뷰 선호 목록을 `score = 0.9/(60 + 리뷰 선호 순위) + 1/(60 + 주 시스템 순위)`로 합쳐 상위 20을 고릅니다. 리뷰 선호 목록에 없으면 30, 주 시스템 순위에 없으면 700입니다.

## 재현에 대해

- 최종 제출 때 실제로 쓴 중간 결과를 4단계에 넣었을 때 결과는 아래와 같았습니다. 세 파일 모두 실제로 제출한 파일과 바이트까지 같은 것을 확인했습니다.
  - 넣은 것: `outputs/V13`, `outputs/V14`, 리뷰 선호 시스템 CSV
  - 나온 것: `제출파일/최종제출_LB0.08627.csv`, 그리고 A·B 단독판(0.08609, 0.08606)
  - 15-core 추정값(`kcore_Et.npy`)도 실제로 쓴 값과 같았습니다.
- 처음부터 다시 실행하면 GPU 계산이 실행마다 조금씩 달라서 바이트까지 같지는 않습니다. 같은 코드로 두 PC에서 돌린 주 시스템 A의 결과는 사용자별 상위 20개 중 평균 18.07개가 겹쳤고, LB도 0.08603 대 0.08604로 거의 같았습니다.
- 이전 최종 제출(LB 0.08604)은 주 시스템 A만 썼습니다. 두 번 실행한 결과를 평균한 뒤 리뷰 선호 시스템과 결합했고, 15-core 보정은 없었습니다. 이 버전의 코드는 git 기록(커밋 18f2d1f)에 있습니다.
