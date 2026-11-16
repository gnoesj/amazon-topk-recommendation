# V1 — 2단계 랭커 확장판: GF-CF·UserKNN 추가와 후보 확대 (권영훈)

> **리더보드 0.07864** (11/16, 당시 팀 최고·3위) · 로컬 Recall@20 0.07628 · 제출 파일 `results/1116_0151_kwonyeonghun_ranker_v6_f3.csv`

최재성(gnoesj)의 2단계 랭커 v5를 출발점으로, 논문과 데이터 분석으로 고른 협업 모델(GF-CF, UserKNN)을 더하고 후보 출처를 넓힌 버전입니다. 이 폴더만으로 실행됩니다.

---

## 1. 한눈에 보기

| | 최재성 v5 (같은 환경 재현) | **V1** |
|---|---|---|
| 후보 출처 | 6개 | 15개 |
| 유저당 후보 | 330 | 598 |
| 후보 recall 상한 (정답이 후보 안에 있는 비율) | 0.199 | 0.272 |
| 로컬 Recall@20 (B 유저 18,022명) | 0.07383 | **0.07628** |
| 차이 (같은 유저 paired bootstrap) | | +0.00245, 95% CI [+0.00081, +0.00410] |
| 리더보드 | (v5 원본 0.07725) | **0.07864** |

## 2. 구성

```
① 후보 생성 (유저마다 15개 출처의 상위 N개를 합침 → 유저당 약 598개)
   협업: RP3beta·EASE top150, BPR·GF-CF·iALS top50/100, UserKNN·같은 날 동시구매 top50
   콘텐츠: LSA(TF-IDF)·문장 임베딩 top50/100
   순서 정보: 파일 순서상 이웃 유저가 본 아이템 top30
② feature 84개 (후보마다)
   각 모델 점수와 유저 안 순위·정규화 값, 브랜드·카테고리 일치, 텍스트 유사도(최대·평균),
   아이템 인기·평점·가격·출시일, 유저 활동 시기와의 차이, 순서 이웃 수
③ 랭커: LightGBM binary (leaves 31, min_child 300, L2 10, lr 0.05)
   fold 3개(분할 시드 42·1·2)로 학습, 시드 3개 평균
④ 유저별 점수 상위 20개 → 제출
```

## 3. 설계 이유와 근거

### 3-1. 왜 2단계 랭커인가 (최재성 v5에서 이어받음)

- Recall@20은 **상위 20개 안에 정답이 들어가느냐**만 봅니다. 한 모델의 점수만으로는 정답의 대부분을 놓칩니다.
- 최재성의 실험에서 EASE와 RP3beta를 단순히 섞는 것은 실패했고(두 모델 모두 "함께 구매" 정보만 써서 맞히는 아이템이 겹침), 여러 신호를 **학습으로 결합**하는 랭커는 성공했습니다(+28.6%).
- 그래서 구조는 유지하고, **랭커가 쓸 수 있는 후보와 신호를 늘리는 것**을 V1의 목표로 잡았습니다.

### 3-2. 왜 아이템-아이템 협업 모델(EASE·RP3beta·GF-CF)인가

**논문 근거**
- Steck, *Embarrassingly Shallow Autoencoders for Sparse Data* (WWW 2019): EASE
- Dacrema 외, *Are We Really Making Much Progress?* (RecSys 2019 최우수 논문): 최신 신경망 모델 대부분이 잘 튜닝한 ItemKNN·RP3beta보다 못함
- Anelli 외, *Challenging the Myth of Graph Collaborative Filtering* (RecSys 2023): RP3beta·EASE가 LightGCN 등 그래프 모델과 대등하거나 우세
- Shen 외, *How Powerful is Graph Convolution for Recommendation?* (CIKM 2021): GF-CF, Amazon-book에서 LightGCN 대비 약 70% 향상 보고

**데이터 근거** (`analysis/evidence.py`)

| 숨긴 정답이 유저 이력과 "함께 구매" 관계로 연결된 비율 | 정답 | 인기 비례 무작위 | 균등 무작위 |
|---|---|---|---|
| 이력 아이템 1개 이상과 연결 | **77.8%** | 66.0% | 51.2% |
| 2개 이상과 연결 | **54.7%** | 39.4% | 21.9% |

→ 정답은 유저가 이미 산 아이템과 "함께 구매" 관계로 강하게 이어져 있습니다. 아이템 간 관계를 학습하는 모델이 맞는 데이터입니다.

**우리 데이터에서 직접 비교** (`analysis/paper_probe.py`, `analysis/ease_sweep.py`, 로컬 검증, 튜닝 최소)

| 모델 | Recall@20 |
|---|---|
| ItemKNN (기준) | 0.0339 |
| RP3beta | 0.0408 |
| GF-CF | 0.0469 |
| **EASE (λ=300)** | **0.0478** |

EASE의 λ는 200~500 구간에서 거의 같고(0.0477~0.0478), 300을 썼습니다.

### 3-3. 왜 후보를 늘렸나

- v5에서도 **정답의 80%가 후보 밖**에 있었습니다. 랭커는 후보 안에서만 고를 수 있으므로 이것이 상한입니다.
- 최재성의 기록에서 v4→v5의 확실한 개선(+6.7%)도 후보 확대에서 나왔습니다.
- 출처를 하나씩 더했을 때 새로 잡히는 정답 (v5 후보 기준, `ranker.py --diag`):

| 추가 출처 | 새 후보/유저 | 상한 증가 |
|---|---|---|
| iALS top100 | 55.8 | +0.0230 |
| GF-CF top100 | 48.4 | +0.0209 |
| BPR top100 | 32.7 | +0.0150 |
| LSA top100 | 44.7 | +0.0118 |
| 문장 임베딩 top100 | 45.0 | +0.0068 |
| 같은 날 동시구매 top50 | 43.5 | +0.0063 |
| UserKNN top50 | 21.2 | +0.0049 |

### 3-4. 유저 등장 순서 신호 (교수님 공지로 이번 대회에 한해 허용)

- `train_reviews.jsonl`은 유저 단위 블록으로 저장돼 있고, 블록 순서가 가까운 유저끼리 같은 아이템을 산 경우가 많습니다 (`analysis/artifact.py`).
  - 바로 옆 유저와 아이템을 공유할 확률 20.2% (무작위 쌍 4.9%). 거리 100이면 무작위 수준으로 사라짐.
  - `train.csv`의 순서와 user_id 번호에는 이 정보가 없습니다.
- ItemKNN에 약하게 섞으면 0.0339 → 0.0391 (+15%), 단독으로는 0.0173으로 약함 (`analysis/artifact2.py`).
- 최재성 v4에서 이미 feature로 넣었고(이웃 수 `ord_cnt*`, 거리 가중 `ord_w30`), V1에서 중요도 1위입니다.
- 추가로 시험한 가설 두 가지는 효과가 없어 넣지 않았습니다 (`analysis/order_theory.py`, `analysis/order_prefix.py`).
- **보고서에 반드시 기술해야 하는 항목입니다** (활용 방법, 성능 영향, 일반화 불가능성).

### 3-5. 평가를 믿을 수 있는가

리더보드는 하루 5회만 볼 수 있으므로 로컬 검증으로 결정합니다. 그 검증이 맞는지 따로 확인했습니다.

| 확인 | 결과 | 스크립트 |
|---|---|---|
| 지표 계산이 공식 수식과 같은가 | 경계 사례 4개 일치, 제출 CSV 왕복 채점 일치 | `analysis/verify_eval.py` |
| test는 어떻게 나뉘었나 | 유저별 `round(0.2 × 이력 수)`, 정답 약 15.3만 개 (유저당 4.25) | `analysis/verify_split_ratio.py` |
| 검증 비율을 20%로 맞춰야 하나 | 아니오. 점수는 정답 개수보다 **보이는 이력 양**에 좌우됨 → 10% 유지 | `analysis/verify_visible.py` |
| 데이터 함정 | 메타의 `rating_number`·`average_rating`은 train 집계값이라 로컬 검증에 누수. 리뷰 파일은 train과 행 순서가 다름 | `analysis/verify_claims.py` |

검증 유저는 반으로 나눠(A/B) A로 랭커를 학습하고 B로만 평가합니다. 구성 비교는 같은 B 유저로 하는 paired bootstrap(2,000회)입니다.

## 4. 결과

- 로컬: v5 재현 0.07383 → **V1 0.07628** (+3.3%)
- feature 중요도(gain) 상위: `ord_w30` 0.112, **`s_gfcf` 0.083**, `s_ease` 0.079, `mx_st` 0.045, `r_bpr` 0.042 — 새로 넣은 GF-CF가 2위
- 리더보드: **0.07864** (리더보드/로컬 = 1.03)

## 5. 시도했지만 넣지 않은 것

| 시도 | 결과 |
|---|---|
| 순서 신호 추가 가설 (양옆 이웃 공통 아이템, 아이템별 위치 구간) | 기존 이웃 수 feature를 넘지 못함 |
| PureSVD (최재성 시험) | 0.026으로 인기순 수준 |
| 이미지(CLIP) 임베딩 (최재성 시험) | 랭커에서 이득 없음 |

## 6. 한계와 주의

- **로컬 개선이 리더보드에서 줄었습니다** (로컬 +3.3% → 리더보드 +1.8%, 비율 1.07→1.03). 원인은 이후 V2에서 진단한 "학습 때 이력 90% / 제출 때 100%" 특징 스케일 차이입니다.
- **순서 신호는 이 데이터셋의 저장 방식에서 생긴 것**이라 다른 데이터나 실서비스에서는 쓸 수 없습니다.
- 제출 파일은 **CPU·LightGBM**으로 만들었습니다. GPU 경로를 추가한 뒤 같은 설정을 XGBoost로 돌리면 로컬 0.0757로 차이가 오차 범위입니다(−0.0006, CI [−0.0019, +0.0007]).

## 7. 파일

| 경로 | 내용 |
|---|---|
| `features.py` | 후보 생성 + feature 계산 (`FeatureBuilderV6`). 후보마다 어느 출처가 뽑았는지 `src` 비트마스크로 기록 |
| `ranker.py` | 후보 구성 비교(`--configs v5eq v6`) → 학습 → 제출 파일. `--diag`로 출처별 상한 |
| `run_all.py` | fold 생성부터 제출 파일까지 한 번에 (이미 만든 fold는 건너뜀) |
| `ease.py` | EASE 단독 실행 + 빠른 학습 함수 |
| `gpu.py` | GPU 계산 (EASE, BPR, iALS, 문장 임베딩). GPU가 없으면 CPU로 자동 전환 |
| `gnoesj_base/` | 최재성(gnoesj) 기반 코드의 수정 없는 사본 (커밋 `30348c3`) |
| `analysis/` | 위 설계 근거를 만든 분석 스크립트 (아래 표) |
| `results/` | 제출 파일, 전체 실행 기록(`V1_run.log`), GPU 랭커 비교 기록 |

**analysis/** (저장소 루트에서 `python scripts/V1_.../analysis/<파일>`로 실행)

| 스크립트 | 보여주는 것 | 절 |
|---|---|---|
| `paper_probe.py` | ItemKNN·RP3beta·GF-CF·EASE 비교 | 3-2 |
| `ease_sweep.py` | EASE λ 탐색, 인기도 비례 정규화 변형 (효과 없음) | 3-2 |
| `../ease.py --lam 150 200 300 400 500` | λ 200~500 구간이 평평함 | 3-2 |
| `evidence.py` | 정답과 이력의 "함께 구매" 연결 비율 | 3-2 |
| `artifact.py`, `artifact2.py` | 순서 신호의 존재와 크기 | 3-4 |
| `order_theory.py`, `order_prefix.py` | 순서 신호 추가 가설 (기각) | 3-4 |
| `verify_eval.py`, `verify_split_ratio.py`, `verify_visible.py`, `verify_claims.py` | 평가 설계 검증 | 3-5 |
| `gpu_checks.py`, `ials_check.py`, `lgb_gpu_bench.py` | GPU 결과가 CPU와 같은지 | 6 |

## 8. 재현 방법

```bash
# 제출 파일과 같은 조건 (CPU, LightGBM) — 약 60분
V1_DEVICE=cpu python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/run_all.py

# GPU 사용 (XGBoost 랭커) — 약 30분, 결과는 오차 범위에서 같음
python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/run_all.py
```

- 패키지: `numpy`, `pandas<3`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `sentence-transformers`, `torch` (GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu128`)
- 데이터: `data/ssu-data-science-amazon-top-k-recommendation/` (또는 환경변수 `DATA_DIR`)
- `outputs/`에 fold 캐시가 약 12GB 생깁니다. 메모리 최대 약 16GB.
- `run_all.py`는 v5 재현본과 V1을 비교한 뒤 더 좋은 쪽으로 제출 파일을 만듭니다.
