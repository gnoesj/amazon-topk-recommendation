# V1 — 2단계 랭커 확장판 (권영훈)

최재성(gnoesj)의 2단계 랭커 v5를 확장한 버전입니다. 이 폴더만으로 실행됩니다 (기반 코드 사본은 `gnoesj_base/`).

## 결과 (11/16)

| | v5 재현본 | V1 (v6) |
|---|---|---|
| 유저당 후보 수 | 330 | 598 |
| 후보 recall 상한 | 0.199 | 0.272 |
| Recall@20 (B 유저 18,022명, LightGBM) | 0.07383 | **0.07628** |

- paired bootstrap: +0.00245, 95% CI [+0.00081, +0.00410], P(차이≤0)=0.002
- 제출 파일: `results/1116_0151_kwonyeonghun_ranker_v6_f3.csv` (CPU·LightGBM으로 생성) → **리더보드 0.07864** (11/16 제출, 팀 최고·3위, LB ≈ local × 1.03)
- 실행 기록: `results/V1_run.log` (전체 과정), `results/gpu_xgboost_v6.log` (GPU 랭커 비교)

### 출처별 후보 기여 (v5 후보에 하나씩 더했을 때)

| 출처 | 새 후보/유저 | 상한 증가 |
|---|---|---|
| iALS top100 | 55.8 | +0.0230 |
| GF-CF top100 | 48.4 | +0.0209 |
| BPR top100 | 32.7 | +0.0150 |
| LSA top100 | 44.7 | +0.0118 |
| 문장 임베딩 top100 | 45.0 | +0.0068 |
| 같은 날 동시구매 top50 | 43.5 | +0.0063 |
| UserKNN top50 | 21.2 | +0.0049 |

feature 중요도(LightGBM gain) 상위: `ord_w30` 0.112, `s_gfcf` 0.083, `s_ease` 0.079, `mx_st` 0.045, `r_bpr` 0.042

## 사용한 기법

| 구분 | 기법 | 출처 |
|---|---|---|
| 후보 생성·점수 | EASE, RP3beta, BPR-MF, iALS, ItemKNN, 같은 날 동시구매, 아이템 전이 | 최재성 v5 |
| 후보 생성·점수 (추가) | GF-CF (Shen 외, CIKM 2021), UserKNN | 이 버전 |
| 콘텐츠 | TF-IDF→LSA, 문장 임베딩(`BAAI/bge-small-en-v1.5`), 브랜드·카테고리 일치 | 최재성 v5 |
| 순서 정보 | train_reviews.jsonl의 유저 블록 순서 이웃 (공지로 허용) | 최재성 v4 |
| 재정렬 | LightGBM 또는 XGBoost (binary), 시드 3개 평균 | 최재성 v5 / 이 버전 |
| 후보 확대 | BPR·LSA·문장 임베딩 top50→100, GF-CF·iALS·UserKNN·동시구매 출처 추가 | 이 버전 |

## CPU / GPU 분담

GPU(CUDA)가 있으면 아래 계산은 자동으로 GPU를 쓰고, 없으면 같은 계산의 CPU 구현으로 전환합니다. 강제로 CPU만 쓰려면 환경변수 `V1_DEVICE=cpu`.

| 계산 | CPU | GPU (RTX 5060 Ti) | 결과 차이 |
|---|---|---|---|
| EASE 역행렬 | 12초 | 4초 | 없음 (Recall 0.04781 동일) |
| BPR-MF 학습 | 52초 | 9초 | 시드 수준 (0.0374 → 0.0370) |
| iALS | 83초 | 3초 | 없음 (점수 차이 1e-5) |
| 문장 임베딩 | 약 8분 | 26초 | 없음 (cosine 1.000000) |
| 후보 선택 (출처별 상위 N) | — | `torch.topk` | 후보 98% 일치 (BPR 난수·동점 처리 차이) |
| fold 1개 생성 전체 | 304초 | 143초 | |
| 랭커 학습 (v6, 1,177만 행) | LightGBM 약 9분 | XGBoost 약 2분 | −0.0006, 95% CI [−0.0019, +0.0007] (차이 없음) |

- **랭커:** 설치되는 LightGBM 배포판에는 GPU 기능이 없어서, GPU에서는 XGBoost(CUDA)를 씁니다. `--booster lgb`로 LightGBM(CPU)을 고를 수 있습니다.
- **CPU에 두는 것:** RP3beta·ItemKNN·동시구매·UserKNN(scipy 희소 행렬), GF-CF의 희소 SVD, TF-IDF→LSA, 점수 계산과 feature 조립(pandas). fold당 약 2분입니다.

## 파일

- `features.py` — 후보 생성 + feature 계산. 후보마다 어느 출처가 뽑았는지 `src` 비트마스크로 기록
- `ranker.py` — 후보 구성 비교(같은 B 유저 paired bootstrap) → 학습 → 제출 파일
- `run_all.py` — 위 과정을 처음부터 끝까지 한 번에 실행 (이미 만든 fold는 건너뜀)
- `gpu.py` — GPU 계산 모음 (EASE, BPR, iALS, 문장 임베딩)
- `ease.py` — EASE 단독 실행 (로컬 0.04781)
- `gnoesj_base/` — 최재성(gnoesj) 기반 코드의 수정 없는 사본 (출처는 그 폴더의 README)
- `results/` — 제출 파일과 실행 기록

## 실행

```bash
python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/run_all.py
```

- 추가 패키지: `lightgbm`, `xgboost`, `sentence-transformers`, `torch`
  - GPU용 PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu128`
- 데이터는 `data/ssu-data-science-amazon-top-k-recommendation/`에 있어야 합니다 (또는 환경변수 `DATA_DIR`).
- `outputs/`에 fold 캐시가 수 GB 생깁니다. OneDrive 동기화 폴더라면 주의하세요.
- 전체 소요: CPU만 약 60분, GPU 사용 시 약 30분 (예상)
