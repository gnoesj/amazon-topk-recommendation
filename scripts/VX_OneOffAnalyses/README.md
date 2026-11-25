# VX — 일회성 분석 스크립트 모음 (권영훈)

> 11/09~11/21에 한 번씩 돌린 확인·진단용 스크립트를 **당시 상태 그대로** 모은 폴더입니다. 버전 실험이 아니라 기록 보존용입니다.
> - 경로가 작업 PC 기준으로 박혀 있거나 인자로 받습니다. 다시 돌리려면 경로를 고쳐야 합니다.
> - 실행 결과 로그는 따로 저장하지 않았습니다. 결론은 아래 표의 "기록 위치"에 남아 있습니다.
> - 이 중 중요한 것은 이후 정식 버전으로 다시 만들었습니다(예: V12 `analysis/data_facts.py`, `analysis/newcand_precision.py`).

## data_checks — 데이터·평가 방식 확인

| 파일 | 날짜 | 확인한 것 | 결론 (기록 위치) |
|---|---|---|---|
| `verify_split_ratio.py` | 11/09 | test 분할 비율 역추적, 로컬 검증 비율 0.1 vs 0.2 | 유저별 train 수 분포가 4 간격으로 튐 → test = 유저별 전체 이력의 20%(원본 15-core), test 정답 약 15.3만 개. 로컬 검증 비율은 0.1 유지 (팀 공유 메모) |
| `verify_visible.py` | 11/09 | 점수 차이의 원인: 보이는 이력 비율 vs 유저당 정답 수 | 유저당 정답 수는 점수에 거의 영향 없음, 보이는 이력 비율이 좌우 |
| `verify_eval.py` | 11/09 | 로컬 평가 코드(`src/metrics.py`) = 대회 공식 수식인지 | 경계 사례까지 일치 |
| `verify_claims.py` | 11/09 | train.csv 결측·중복·범위, 메타 평점 수·평균 평점 | 결측·중복 없음. 메타 평점 수·평균 평점이 train 개수·평균과 정확히 같음 → 로컬 fold에서 누수 (V9 README 0절) |
| `meta_check.py` | 11/21 | 상품 메타 필드별 채움 비율 | 설명 41.9%, 가격 90.2%, bought_together 같은 공동구매 필드 없음 (V12 사전 조사) |

## ordering_artifact — 파일 순서 신호

| 파일 | 날짜 | 확인한 것 | 결론 (기록 위치) |
|---|---|---|---|
| `artifact.py` | 11/15 | train_reviews.jsonl의 행 순서: 연속 행이 같은 유저·같은 상품일 비율 vs 무작위로 섞었을 때 | 파일 순서에 우연보다 강한 구조가 있음 (교수님 공지로 사용 허용, 보고서 기술 의무) |
| `artifact2.py` | 11/15 | ItemKNN에 "파일 순서상 이웃 유저의 상품" 신호를 더하면 | ItemKNN 0.0339 → +0.3·이웃 신호 0.0391. 이후 V1부터 순서 이웃 특징·후보(ord_*)로 사용 (V1 README) |

## diagnostics — 진단

| 파일 | 날짜 | 확인한 것 | 결론 (기록 위치) |
|---|---|---|---|
| `learning_curve.py` | 11/18 | 랭커 학습 fold 수에 따른 점수 | fold 1 → 2 → 3: 0.07537 → 0.07605 → 0.07724, 포화 전 → V8(fold 16개) 결정 (V8 README) |
| `kcore_residual.py` | 11/18 | k-core 보정(적게 나온 상품일수록 정답이 상대적으로 많은 쏠림)이 랭커에 남기는 몫 | 랭커가 이미 대부분 반영, 남는 효과 없음 → 적용 안 함 |
| `cold_share.py` | 11/18 | 정답을 상품 구매 수 구간으로 나눠 정답 비중·후보 포함률·적중률 | 비인기 상품이 정답의 다수인데 후보 포함률이 낮음 → 비인기 후보 실험의 출발점 (`VX_TailTextCandidates`) |
| `content_only_conv.py` | 11/18 | 텍스트 출처로만 뽑힌 기존 후보가 top-20에 드는 비율 | 6.9% (협업 근거 있는 비인기 후보 28.6%). 정식 버전은 `VX_FashionCLIP_ImageSimilarity/analysis/tail_conversion.py` |
| `local_changes.py`, `local_changes_v7.py` | 11/17~18 | 로컬 예측에서 랭커·혼합 비중을 바꿀 때 유저당 바뀌는 추천 수 | V6·V7 README의 "유저당 몇 개 다름" 수치 |

## submission_checks — 제출 파일 검사

`check_v5.py` ~ `check_v8.py` (11/16~18): 열 이름, sample_submission과 같은 유저 순서, 유저당 서로 다른 20개, 이미 산 상품 여부. 결과는 각 버전 README의 "제출 파일 검사" 줄에 있습니다.

## early_drafts — V1 이전 초안 (11/15~16)

| 파일 | 내용 |
|---|---|
| `kwonyeonghun_ease.py` | EASE 단독 추천 (이후 V1 폴더의 `ease.py`로 발전) |
| `kwonyeonghun_v6_features.py`, `kwonyeonghun_v6_ranker.py` | 최재성 님 v5 특징 생성기·랭커를 상속해 GF-CF·UserKNN 점수와 후보 출처를 더한 "2단계 랭커 v6" 초안. 이후 버전 이름 규칙을 정하면서 V1 폴더(`scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/`)로 정리 |

초안은 저장소 최상위 `scripts/`의 팀원 코드(`gnoesj_features.py` 등)를 직접 불러쓰는 형태라 그대로는 돌지 않습니다.
