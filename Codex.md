# Amazon Top-K Recommendation 팀 프로젝트

## 1. 프로젝트 개요

- 대회: **[SSU-DataScience] Amazon top-k recommendation**
- 플랫폼: Kaggle
- 문제 유형: 암묵적 피드백 기반 **Top-K 추천**
- 데이터 도메인: Amazon의 **Clothing, Shoes and Jewelry** 구매·리뷰 데이터
- 목표: 각 테스트 사용자에게 향후 상호작용할 가능성이 높은 상품을 **정확히 20개** 추천
- 대회 링크: <https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation>
- 마감: **12월 4일(금) 23:59**

사용자의 과거 상품 상호작용을 바탕으로 다음 관심 상품을 예측한다. 기본 접근은 사용자–아이템 ID만 사용하는 협업 필터링이며, 제공된 상품 제목·이미지·카테고리·리뷰 텍스트도 성능 개선에 사용할 수 있다.

## 2. 핵심 과제

1. `train.csv`의 사용자–아이템 interaction으로 추천 모델을 학습한다.
2. 별도 validation 데이터가 없으므로 `train.csv`에서 검증 데이터를 직접 분리한다.
3. `test.csv`의 모든 `user_id`에 대해 추천 `item_id` 20개를 생성한다.
4. 각 사용자의 학습 이력에 이미 등장한 아이템은 테스트 정답이 아니므로 추천 후보에서 제외한다.
5. 결과를 `sample_submission.csv`와 같은 형식으로 저장한다.

Baseline은 사용자와 상품 ID만 활용하는 협업 필터링 모델(예: LightGCN)이다. 제공된 메타데이터나 리뷰를 결합해 baseline을 넘는 것이 주요 개선 방향이다.

## 3. 데이터 개요

- 출처: **Amazon Reviews 2023**, Clothing, Shoes and Jewelry 카테고리 가공 데이터
- 사용자 수: **36,043명**
- 아이템 수: **19,547개**
- train interaction 수: **615,942건**
- `user_id`: 0~36,042의 정수 ID
- `item_id`: 0~19,546의 정수 ID
- `test.csv`의 모든 사용자는 `train.csv`에도 등장한다.
- 사용자별 interaction 일부가 비공개 test 정답으로 분리되어 있다.
- 사용자의 test 정답 아이템은 그 사용자의 train interaction에 등장하지 않는다.

데이터는 비상업적 학술 연구 및 교육 목적으로만 사용할 수 있으며, 대회 참가자 외 제3자에게 재배포할 수 없다.

## 4. 제공 파일과 컬럼

| 파일 | 용도 |
|---|---|
| `train.csv` | 학습용 interaction 데이터: `user_id`, `item_id`, `rating`, `timestamp` |
| `test.csv` | 추천을 생성해야 하는 `user_id` 목록(36,043명) |
| `sample_submission.csv` | 제출 형식 예시 |
| `item_meta.jsonl` | 상품 title, 이미지 URL, 카테고리 등의 메타데이터(선택) |
| `train_reviews.jsonl` | train interaction에 대응하는 리뷰 데이터(선택). 실제 파일 순서는 `train.csv`와 다름 |

### `train.csv`

- `user_id`: 사용자 ID
- `item_id`: 아이템 ID
- `rating`: 사용자 평점(1~5)
- `timestamp`: 리뷰 작성 시각인 Unix timestamp. 단위는 **밀리초**이므로 날짜 변환 시 반드시 반영한다.

### `test.csv`

- `user_id`: 추천 대상 사용자 ID
- 총 36,043명의 사용자가 포함되며 정답 아이템은 공개되지 않는다.

### `sample_submission.csv`

- `user_id`: 사용자 ID
- `item_id`: 사용자에게 추천할 아이템 ID 20개를 공백으로 연결한 문자열

### `item_meta.jsonl`

모든 아이템 19,547개가 포함된 JSON Lines 파일이다. 일부 필드는 비어 있을 수 있으므로 결측값 처리가 필요하다.

| 필드 | 의미 |
|---|---|
| `item_id` | 아이템 ID |
| `title` | 상품명 |
| `main_category` | 대분류 |
| `categories` | 계층형 카테고리 목록 |
| `store` | 판매처 또는 브랜드 |
| `features` | 상품 특징 문구 목록 |
| `description` | 상품 설명 목록 |
| `details` | 기타 상세 정보 dict |
| `price` | USD 기준 가격 |
| `images` | 이미지 목록. `thumb`, `large`, `hi_res` URL 및 `variant` 포함 |
| `average_rating` | 상품 평균 평점 |
| `rating_number` | 상품 평점 개수 |

### `train_reviews.jsonl`

- `user_id`, `item_id`: `train.csv`와 같은 키
- `title`: 리뷰 제목
- `text`: 리뷰 본문
- `helpful_vote`: 도움이 됨 투표 수
- `verified_purchase`: 구매 인증 여부
- 실제 파일은 `train.csv`와 행 순서가 다르다. 행 번호로 결합하지 말고 반드시 `user_id`, `item_id` 두 키로 결합한다.
- 두 파일은 각각 615,942행이며, `(user_id, item_id)`의 집합과 개수는 정확히 일치한다.
- 모든 `(user_id, item_id)` 조합이 유일하므로 두 키로 안전하게 1:1 결합할 수 있다.

모든 메타데이터 컬럼을 사용할 필요는 없다. 실험 목적에 맞는 필드만 선택해 메모리와 전처리 시간을 관리한다.

## 5. 실제 파일 분석 결과

### 데이터 품질과 구조

- `train.csv`: 615,942행, 결측치 0건, 완전 중복 0건
- 사용자–아이템 쌍도 모두 유일하며 반복 interaction이 없다.
- `test.csv`: 36,043명, 중복·결측 없음. train의 사용자 집합과 정확히 같다.
- 모든 19,547개 아이템이 train에 최소 7회 이상 등장한다.
- 따라서 신규 사용자·신규 아이템 cold-start는 없다. ID 기반 협업 필터링을 바로 적용할 수 있다.
- interaction 행렬 밀도는 약 **0.0874%**로 매우 희소하다.

### 사용자와 아이템 분포

- 사용자별 interaction: 최소 12개, 중앙값 14개, 평균 17.09개, 90% 지점 24개, 최대 387개
- 아이템별 interaction: 최소 7개, 중앙값 20개, 평균 31.51개, 90% 지점 59개, 최대 4,617개
- 상위 1% 아이템이 전체 interaction의 9.29%, 상위 10%가 35.44%를 차지한다.
- `item_id=15779`는 4,617건으로 두 번째 아이템 713건보다 훨씬 많아 강한 인기 이상치다.

인기 상품 추천은 유효한 첫 baseline이지만, 인기 편향이 크므로 개인화 모델과 비교해야 한다.

### 평점과 시간

- 평균 평점은 4.279점이다.
- 평점 5점이 387,361건(62.9%), 4~5점이 약 80.0%로 긍정 평점에 치우쳐 있다.
- interaction 기간은 2006-07-16부터 2023-06-11까지다.
- 목표는 평점 예측이 아니라 상호작용 추천이므로 첫 모델은 모든 interaction을 positive feedback으로 처리한다.
- 이후 평점 또는 최신성 가중치가 Recall@20을 높이는지 별도 실험한다.

### 메타데이터 품질

- `item_meta.jsonl`: 19,547행, 파싱 오류 0건, 모든 아이템 ID를 정확히 한 번씩 포함
- `title`, `categories`, `average_rating`, `rating_number`: 결측 없음
- 주요 결측률: `description` 58.10%, `price` 9.77%, `main_category` 1.48%
- 이미지는 4개 아이템만 비어 있고, 19,542개 아이템에 MAIN 이미지가 있다.
- 카테고리 2단계 기준 Women 12,998개, Men 3,448개로 여성 상품 비중이 높다.
- 가격 중앙값은 $24.99이며 숫자 가격이 있는 아이템은 17,637개다.
- `rating_number`는 모든 아이템에서 train interaction 수와 정확히 같다.
- `average_rating`도 모든 아이템에서 train 평점 평균과 정확히 같다.

`rating_number`와 `average_rating`은 train에서 다시 계산할 수 있는 집계값이다. Validation에서는 전체 train 기준 값을 그대로 쓰면 holdout 정보가 섞이므로, 학습 fold에서만 다시 계산한다.

### 리뷰 데이터

- `train_reviews.jsonl`: 615,942행, 파싱 오류 0건
- 리뷰 본문이 빈 행은 19건뿐이다.
- 구매 인증 리뷰는 553,203건(89.8%)이다.
- 리뷰 본문 길이 중앙값은 115자, 평균은 약 190자다.
- train과 같은 위치에 같은 키가 있는 행은 전체 중 단 2행뿐이다.
- 그러나 두 파일의 `(user_id, item_id)` multiset은 정확히 일치한다.

Validation을 나눈 뒤 학습 fold에 해당하는 리뷰만 모델 학습에 사용한다. Validation interaction의 리뷰 텍스트를 학습에 넣으면 정답 정보 누수가 된다.

### 샘플 제출 파일

- 36,043명의 사용자와 사용자당 20개 아이템 형식은 정확하다.
- 중복 추천이나 범위 밖 아이템은 없다.
- 다만 618명에서 총 622개의 train 이력 아이템을 추천한다.
- 샘플은 형식 예시일 뿐 예측 결과가 아니므로 그대로 제출하지 않는다.

## 6. 평가 지표: Recall@20

평가식은 다음과 같다.

```text
Recall@20 = Σ_u |Top20_u ∩ GT_u| / Σ_u min(|GT_u|, 20)
```

- `Top20_u`: 사용자 `u`에게 추천한 상위 20개 아이템 집합
- `GT_u`: 사용자 `u`의 테스트 정답 아이템 집합
- 분자: 전체 사용자에 대해 Top-20 안에서 맞힌 정답 아이템 수의 합
- 분모: 전체 사용자의 정답 수 합. 사용자별 정답은 최대 20개까지만 반영
- 점수가 높을수록 좋다.

이는 사용자별 Recall을 단순 평균한 값이 아니라, 전체 적중 수를 전체 평가 대상 정답 수로 나누는 **micro 방식의 Recall@20**이다. 정답 수가 많은 사용자가 최종 점수에 더 큰 영향을 줄 수 있다.

## 7. 제출 형식

```csv
user_id,item_id
0,1523 887 42 991 102 55 301 88 9 1204 43 11 90 203 405 601 77 12 99 30
1,204 15 3390 88 501 22 10 94 33 1102 5 70 82 44 91 100 203 4 56 701
```

필수 조건:

- 컬럼명은 정확히 `user_id`, `item_id`
- `test.csv`의 모든 사용자를 포함
- 사용자마다 아이템을 **정확히 20개** 기입
- 아이템 ID는 한 셀 안에서 공백으로 구분
- 사용자별 추천 목록에 중복 아이템이 없어야 함
- 학습 이력에 등장한 아이템은 제외
- 점수가 높은 순서로 정렬 권장

## 8. 대회 및 데이터 사용 규칙

- 개인 또는 최대 4명의 팀으로 참가할 수 있다.
- 각 참가자는 하나의 Kaggle 계정만 사용하고 하나의 팀에만 속할 수 있다.
- 모든 팀원은 대회에 개인적으로 등록한 뒤 Kaggle에서 공식적으로 팀 병합을 완료해야 한다.
- 팀 병합은 되돌릴 수 없으며, 병합 전 제출 횟수도 합산될 수 있다.
- 병합 후 인원과 누적 제출 수가 대회의 제한을 초과하면 안 된다.
- 하루 최대 제출 횟수는 5회이며 매일 **UTC 00:00(한국 시간 09:00)**에 초기화된다.
- 외부 데이터셋 사용은 금지된다.
- 원본 Amazon Reviews 데이터를 별도로 내려받아 테스트 정답을 찾거나 학습에 활용해서는 안 된다.
- 제공 데이터는 비상업적 학술 연구 및 교육 목적으로만 사용하고 제3자에게 재배포하지 않는다.
- 제공된 validation·test를 사람이 직접 라벨링하거나 사람의 판단으로 정답을 만들어서는 안 된다.
- 공개 사전학습 텍스트·이미지 모델을 사용해 **제공된 메타데이터**에서 특징을 추출하는 것은 허용된다.
- 사용하는 오픈소스 코드는 OSI 승인 라이선스이며 상업적 사용을 제한하지 않아야 한다.
- 대회 관련 코드와 데이터의 비공개 공유는 Kaggle에서 공식 병합된 같은 팀 내부에서만 허용된다.
- 다른 팀이나 팀 외부 사람에게 비공개로 코드·데이터를 전달하면 실격될 수 있다.
- 코드를 공개하려면 모든 참가자가 볼 수 있는 해당 대회의 Kaggle Discussion 또는 Notebook에서 공유해야 한다.
- 팀 GitHub 저장소 접근 권한은 공식 팀원에게만 부여하고 대회 기간에는 비공개로 유지한다.
- 허용 범위의 최종 판단은 Kaggle의 `Rules` 탭을 따른다.
- Kaggle 기본 규정은 대회별 규정과 충돌할 때 우선한다.
- 기본 규정은 Private Leaderboard가 최종 순위를 정한다고 설명한다. 대회별 안내의 “마감 시점 leaderboard” 문구만으로 100% Public이라고 단정하지 않는다.
- 동점이면 더 먼저 제출한 항목이 우선한다.
- Kaggle 또는 주최자가 규정 준수 확인을 위해 코드와 문서를 요구할 수 있으므로 모든 실험을 재현 가능하게 보관한다.

## 9. 제출물 및 평가 비중

- 모델 및 실험 코드 압축 파일
- 지정 양식의 최종 보고서
- 리더보드: 70점
  - baseline 통과: 40점
  - 리더보드 순위: 30점(순위에 따른 선형 배점)
- 보고서: 30점
  - 문제 이해
  - 데이터 분석
  - 모델 설계 및 방법론
  - 실험과 성능 개선
  - 결과 분석

따라서 최고 점수만 추구하기보다, 재현 가능한 실험 기록과 개선 근거를 함께 남겨야 한다.

## 10. 권장 실험 방향

아래 내용은 대회 필수 조건이 아니라 프로젝트 수행을 위한 작업 지침이다.

### 검증 설계

- 대회 안내의 기본 권장안은 사용자별 interaction 중 약 10%를 무작위로 분리하는 방식이다.
- `timestamp`가 제공되므로 실제 다음 상호작용 예측과 가까운 사용자별 시간 순서 holdout도 별도 실험해 두 방식의 leaderboard 상관을 비교할 수 있다.
- validation 정답을 학습에서 제거하고, 학습 이력 아이템을 후보에서 제외한 뒤 공식과 동일한 Recall@20을 계산한다.
- 모든 모델과 실험에서 같은 split을 사용해 비교 가능성을 유지한다.
- interaction 수가 적은 사용자도 학습 이력이 남도록 split의 최소 학습 개수를 보장한다.
- random split을 사용할 때는 seed를 고정한다.

### 모델 발전 순서

1. 데이터 로딩, validation split, Recall@20, 제출 검증 코드를 먼저 완성한다.
2. 전체 인기 상품 추천으로 end-to-end 파이프라인과 첫 Kaggle 제출을 검증한다.
3. 사용자별 카테고리·브랜드 선호를 반영한 간단한 개인화 baseline을 만든다.
4. ID 기반 협업 필터링 baseline을 구축한다.
5. LightGCN 또는 다른 implicit-feedback 추천 모델을 실험한다.
6. 제목·카테고리·리뷰 텍스트 특징을 결합한다.
7. 필요할 때만 이미지 특징을 결합한다.
8. 검증된 모델의 후보와 점수를 결합해 앙상블·재순위화한다.

처음부터 이미지나 복잡한 딥러닝을 시작하지 않는다. 제출 파이프라인과 단순 baseline을 먼저 완성해야 이후 개선 효과를 정확히 비교할 수 있다.

### 실험 기록

각 실험마다 다음을 남긴다.

- 실험 이름과 목적
- 데이터 전처리 및 validation split
- 사용 특징과 모델 구조
- 하이퍼파라미터 및 random seed
- validation Recall@20
- Kaggle 점수와 제출 시각
- 이전 실험 대비 변경점과 결과 해석
- 학습 시간 및 사용 자원

## 11. 제출 전 점검표

- [ ] `test.csv`의 모든 `user_id`가 한 번씩 포함됨
- [ ] 각 사용자에게 정확히 20개의 아이템이 있음
- [ ] 사용자별 추천 목록에 중복이 없음
- [ ] 사용자의 train interaction 아이템이 추천 목록에 없음
- [ ] 모든 추천 아이템이 허용된 아이템 ID 집합에 속함
- [ ] 컬럼명이 `user_id`, `item_id`로 정확함
- [ ] 아이템 ID가 공백으로 구분됨
- [ ] CSV 저장 후 다시 읽어 형식과 행 수를 검증함
- [ ] 외부 데이터를 사용하지 않음
- [ ] 제공 원본 데이터나 파생 데이터를 제3자에게 재배포하지 않음
- [ ] GitHub 저장소 접근자가 Kaggle에서 공식 병합된 팀원인지 확인함
- [ ] 사용한 사전학습 모델과 오픈소스 라이선스를 기록함
- [ ] validation·test를 사람이 직접 라벨링하거나 추정하지 않음
- [ ] `timestamp`를 밀리초 단위로 올바르게 변환함
- [ ] 리뷰는 행 번호가 아니라 `user_id`, `item_id`로 결합함
- [ ] validation interaction의 리뷰를 학습에 사용하지 않음
- [ ] validation용 `average_rating`, `rating_number`를 학습 fold에서 다시 계산함
- [ ] 코드, 설정, seed와 실험 결과가 보고서용으로 기록됨

## 12. Codex 작업 원칙

이 프로젝트를 지원할 때 다음을 기본 전제로 삼는다.

- 공식 지표와 동일한 Recall@20 구현을 우선 검증한다.
- 데이터 누수와 test 정답 탐색 가능성이 있는 접근은 사용하지 않는다.
- validation 설계가 실제 leaderboard 조건과 최대한 맞는지 먼저 확인한다.
- 추천 생성 후 seen-item 제외, 중복 제거, 20개 보충 로직을 반드시 검증한다.
- 모델 개선은 한 번에 한 가지 핵심 변경을 적용하고 재현 가능한 방식으로 비교한다.
- 보고서에 사용할 수 있도록 실험 의도, 결과, 해석을 함께 정리한다.

## 13. 출처

- 사용자가 제공한 Kaggle Overview 내용 및 평가 지표 이미지
- 사용자가 제공한 Kaggle Data 탭의 Dataset Description
- 사용자가 제공한 Kaggle Competition Rules 및 Foundational Rules
- 사용자가 내려받은 실제 대회 데이터 5개 파일에 대한 2026-11-09 점검 결과
- McAuley Lab, *Amazon Reviews 2023*: <https://amazon-reviews-2023.github.io/>
- Espina and jongyoonC, *[SSU-DataScience] Amazon top-k recommendation*, Kaggle, 2026

## 14. 팀 GitHub와 작업 환경

- 팀 원격 저장소: <https://github.com/KwonYeongHun/DataMining_TeamProject.git>
- 기본 브랜치: `main`
- 2026-11-09 기준 확인한 최신 `main` 커밋: `bf8edd7`
- 팀원 네 명이 함께 사용하는 저장소이며, 데이터·제출 파일·모델 파일은 커밋하지 않는다.
- 노트북에는 별도 GPU가 없다.
- 실제 모델 학습은 **RTX 3060 데스크톱에 SSH로 접속**해 진행할 예정이다.
- SSH 접속 별칭: `linux-codex`
- 2026-11-09 실제 SSH 접속 확인 완료
  - 호스트명: `chan-System-Product-Name`
  - 운영체제: Linux, kernel `6.8.0-147-generic`, x86_64
  - GPU: NVIDIA GeForce RTX 3060, VRAM 12,288 MiB
  - NVIDIA 드라이버: `595.99.02`
- 원격 실행 환경 점검 결과:
  - Python `3.12.3` 설치됨
  - 저장소 clone 및 데이터 연결 완료
  - 프로젝트 가상환경 및 의존성 설치 완료
- 프로젝트 가상환경: `/home/chan/.venvs/datamining-team`
- `/home/chan`에서 활성화: `source .venvs/datamining-team/bin/activate`
- 설치된 핵심 버전:
  - NumPy `2.5.4`
  - pandas `2.3.3`
  - SciPy `1.18.1`
  - scikit-learn `1.9.1`
  - PyTorch `2.14.1+cu126`
  - CUDA runtime `12.6`
- `pip check`: 의존성 오류 없음
- PyTorch CUDA 인식: 정상, `NVIDIA GeForce RTX 3060`, `cuda:0`
- GPU 1024×1024 행렬곱 테스트: 성공
- popularity baseline `--no-submit` 재현: Local Recall@20 `0.02272`, validation 36,043명·58,726행
- 원격 작업 경로: `/home/chan/DataScience/DataMining_TeamProject`
- 원격 Kaggle 데이터 경로: `/home/chan/DataScience/ssu-data-science-amazon-top-k-recommendation`
- 저장소 기본 데이터 경로에는 위 데이터 폴더를 가리키는 심볼릭 링크가 연결되어 있다.
- GitHub 전용 SSH 별칭: `github-zobbo0408`
- GitHub 인증 계정: `zobbo0408`
- Git 원격 `origin`: `git@github-zobbo0408:KwonYeongHun/DataMining_TeamProject.git`
- 현재 로컬 작업 브랜치: `zobbo0408`
- 로컬 `zobbo0408`은 `origin/zobbo0408`을 추적한다.
- 2026-11-09 기준 로컬 `zobbo0408`에 `origin/main`을 fast-forward 병합해 `bf8edd7`로 동기화했다.
- 로컬 브랜치는 `origin/zobbo0408`보다 3커밋 앞서지만 저장소 규칙에 따라 push하지 않았다.
- SSH 접속 정보, 비밀번호, 토큰, Kaggle 인증 파일은 문서나 Git에 기록하지 않는다.
- 단순 EDA와 인기 추천은 CPU로 가능하지만 LightGCN, 텍스트·이미지 임베딩은 데스크톱 GPU에서 수행한다.

### 데스크톱 작업 원칙

1. 데스크톱에서 원격 저장소를 clone한다.
2. Kaggle 데이터는 저장소의 ignore된 `data/ssu-data-science-amazon-top-k-recommendation/` 아래에 둔다.
3. Python 가상환경과 의존성을 설치한다.
4. GPU 모델을 쓰기 전 NVIDIA 드라이버, CUDA 인식, PyTorch CUDA 사용 여부를 확인한다.
5. 오래 걸리는 실험은 SSH 연결이 끊겨도 계속되도록 `tmux` 또는 동등한 세션 관리 도구에서 실행한다.
6. 제출 CSV는 Git에 올리지 않고 `EXPERIMENTS.md`에 설정과 점수만 기록한다.

## 15. 팀 저장소 baseline 분석

### 현재 구조

- `scripts/baseline_popularity.py`: 전체 인기순 baseline의 validation과 제출 생성
- `src/config.py`: 데이터 경로, 사용자·아이템 수, K, seed, validation 비율
- `src/data.py`: CSV·JSONL 로딩과 CSR interaction 행렬 생성
- `src/split.py`: 사용자별 약 10% 랜덤 holdout
- `src/metrics.py`: 공식 micro Recall@20
- `src/topk.py`: batch별 Top-20 추출과 seen-item 제외
- `src/submission.py`: 제출 형식 검증과 CSV 저장
- `EXPERIMENTS.md`: 로컬 점수와 Kaggle 점수 기록

### 확인된 장점

- 공식 Recall@20 계산 방식이 올바르다.
- seed 42의 공통 validation split을 사용해 팀원 간 실험 비교가 가능하다.
- train 이력 아이템을 추천 점수에서 제외한다.
- 제출 전 사용자 누락, 아이템 수, 중복, ID 범위를 검사한다.
- 데이터 로딩·평가·추천·제출 코드가 분리되어 새 모델을 추가하기 쉽다.
- 리뷰 파일을 행 번호가 아니라 두 키로 결합해야 한다는 실제 데이터 문제를 이미 반영했다.
- Python 파일 8개의 문법 파싱은 모두 통과했다.

### 현재 성능과 한계

- 현재 구현 모델은 비개인화 전체 인기순 하나다.
- 저장소 기록 기준 local Recall@20은 **0.02272**다.
- 주최 측 LightGCN 기준점은 leaderboard **0.04187**로 기록되어 있다.
- popularity baseline은 CPU 모델이며 RTX 3060을 사용하지 않는다.
- PyTorch가 `requirements.txt`에서 주석 처리되어 있어 GPU 모델 환경은 별도로 구성해야 한다.
- 자동 테스트가 없어 metric, split, seen-item 제외, 제출 검증의 회귀 오류를 잡기 어렵다.
- README와 `EXPERIMENTS.md`는 리더보드가 100% Public이라고 단정하지만, 첨부된 Rules에는 이를 확인할 근거가 없다. Kaggle의 실제 Public/Private split 설정을 확인하기 전에는 최종 점수 전략의 전제로 사용하지 않는다.
- 리뷰 로더는 JSONL 전체를 Python list에 담은 뒤 DataFrame으로 바꿔 메모리 사용량이 크다. 리뷰 모델에서는 필요한 열만 읽거나 chunk·parquet 캐시를 사용한다.
- 동일 점수 아이템의 tie-break 규칙이 없어 NumPy 버전에 따라 인기 baseline의 동점 순서가 달라질 수 있다.
- 제출 검증에서 seen-item 추천은 오류가 아니라 경고만 출력한다. 최종 제출 전에는 0개인지 강제 확인한다.
- 제출 파일명이 분 단위라 같은 분에 같은 모델을 두 번 실행하면 파일을 덮어쓸 수 있다.

### 문서상 수정 필요 사항

- README의 `2026-12-04 (목)`은 요일이 잘못되었다. 2026-12-04는 **금요일**이다.
- clone 뒤 이동 경로가 실제 저장소 이름과 다른 `cd datamining_team`으로 적혀 있다.
- 폴더 설명은 `src/` 변경 시 PR을 요구하지만 협업 규칙은 main 직접 push라고 적혀 있어 서로 모순된다.
- “100% public leaderboard”와 “마감 점수가 곧 최종 점수” 문구는 Kaggle 설정을 확인한 뒤 확정해야 한다. 기본 규정상 최종 순위는 Private Leaderboard가 결정한다.

### 다음 개발 순서

1. 데스크톱 SSH·CUDA·가상환경을 준비한다.
2. 현재 popularity baseline을 같은 데이터로 재현한다.
3. 공통 모듈에 최소 단위 테스트를 추가한다.
4. 개인화 CPU baseline인 ItemKNN 또는 EASE를 추가한다.
5. RTX 3060에서 LightGCN을 학습해 0.04187 기준점을 넘는지 확인한다.
6. 이후 카테고리·제목 특징과 협업 필터링 결과를 결합한다.

## 16. Temporal split 및 분할 진단 실험 분석

2026-11-09 `main`의 `bf8edd7` 커밋에서 다음 기능이 추가되었다.

- `split_per_user(..., mode="random")`: 기존 사용자별 무작위 10% holdout
- `split_per_user(..., mode="temporal")`: 사용자별 timestamp가 가장 최근인 약 10% holdout
- `scripts/sean237333_probe_split.py`: 분할 방식 진단용 세 모델 비교 및 제출 파일 생성

### 로컬 결과

| 모델 | random | temporal |
|---|---:|---:|
| 전체 인기순 | 0.02272 | 0.02577 |
| 시점 인기순(마지막 시점 ±45일) | 0.01883 | 0.02739 |
| ItemKNN | 0.03387 | 0.02403 |
| ItemKNN ÷ 시점 인기순 | 1.80 | 0.88 |

ItemKNN은 random에서 강하고 시점 인기순은 temporal에서 강해, 두 분할에 대한 진단 모델 역할은 분명하다.

### 구현 평가

- temporal 모드는 사용자별 최신 timestamp를 안정 정렬한 뒤 holdout하므로 의도대로 구현되어 있다.
- 잘못된 mode 입력을 차단하고 기존 random을 기본값으로 유지해 하위 호환성이 있다.
- ItemKNN은 아이템 공출현과 cosine 계열 정규화를 사용한 합리적인 개인화 baseline이다.
- full train 재학습, seen-item 제외, 제출 형식 검증까지 기존 파이프라인을 재사용한다.

### 해석 시 주의점

- 두 모델의 leaderboard 순위만으로 숨은 test 분할 방식을 확정할 수는 없다. 모델 구조, 하이퍼파라미터, test 표본 차이도 점수에 영향을 준다.
- `1.5배` 판정 기준은 로컬 결과에서 얻은 경험적 기준이며 통계적으로 보장된 임계값은 아니다.
- 시점 인기순은 사용자의 마지막 train 시점 전후 ±45일을 사용한다. 뒤쪽 45일은 해당 사용자 관점의 미래 기간이므로 temporal local 점수를 높이는 비인과적 정보가 섞일 수 있다.
- 안전한 비교를 위해 과거 90일 `[t-90일, t]`만 쓰는 causal time-pop 모델도 함께 측정한다.
- day 단위 cache가 같은 날의 첫 사용자 timestamp를 재사용하므로, 같은 날 다른 시각의 사용자는 최대 하루가량 다른 창을 공유한다. day 중심으로 명시적으로 반올림하거나 cache key를 정확한 window 경계로 바꾼다.
- Public/Private leaderboard 구성이 확정되지 않았으므로 Public LB 비교에 과도하게 맞추지 않는다.
- 기본 실행은 제출 파일 3개를 만들지만 판별의 핵심은 ItemKNN과 시점 인기순 두 개다. 팀 제출 횟수를 아끼려면 전체 인기순 제출은 생략할 수 있다.

### 권장 판정 방식

1. 먼저 local random·temporal 결과를 재현한다.
2. causal time-pop 모델을 추가해 기존 ±45일 모델과 차이를 확인한다.
3. 팀과 합의 후 ItemKNN과 time-pop 두 제출만 비교한다.
4. 차이가 크면 더 잘 맞는 split을 주 검증으로 사용하되, 다른 split 점수도 계속 기록한다.
5. 최종 모델은 두 split에서 모두 크게 무너지지 않는지 확인한다.

## 17. 추천 시스템 강의 분석 및 1차 개발 결과

### 강의 핵심과 대회 적용

- L12: 상품 텍스트를 TF-IDF 벡터로 만들고 사용자 이력으로 프로필을 구성하는 content-based 추천을 설명한다. 이후 제목·카테고리·브랜드를 이용한 보조 모델로 적용할 수 있다.
- L13: user/item 기반 협업 필터링, cosine 계열 유사도, kNN과 hybrid 추천을 다룬다. 현재 성능이 가장 좋은 1차 모델의 핵심 근거다.
- L14: item-item 가중치를 데이터에서 직접 학습하고 local/global 효과를 구분한다. 향후 SLIM 계열 모델로 발전시킬 수 있다.
- L15: 정규화된 matrix factorization, 사용자·아이템 잠재요인, bias와 시간 효과를 다룬다. GPU BPR-MF 실험의 표현 모델로 사용했다.
- L16: implicit feedback, one-class 문제, BPR pairwise loss와 negative sampling, Recall@K를 다룬다. 대회 목표와 가장 직접적으로 연결된다.

### 작성한 코드

- `scripts/zobbo0408_bpr_mf.py`
  - PyTorch 기반 BPR matrix factorization
  - 사용자·아이템 embedding과 item bias 사용
  - uniform 또는 popularity-weighted unseen negative sampling 지원
  - early stopping, validation Recall@20, full-train 재학습, 제출 생성 지원
- `scripts/zobbo0408_hybrid.py`
  - implicit item-item co-occurrence 기반 asymmetric cosine ItemKNN
  - 사용자 이력 기반 개인화 점수와 log-popularity prior 결합
  - seen-item 제거 후 정확히 20개 추천
  - random/temporal validation, 하이퍼파라미터 탐색, 전체 학습 및 제출 생성을 한 파일에서 지원

### 2026-11-09 random split 실험 결과

| 모델 | Recall@20 |
|---|---:|
| 전체 인기순 | 0.02272 |
| 팀 기본 ItemKNN (`alpha=0.5`) | 0.03387 |
| BPR-MF, uniform negative | 0.01481 |
| BPR-MF, popularity negative 5개 | 0.01185 |
| 최종 ItemKNN+popularity hybrid | **0.04558** |

최종 hybrid 설정은 `alpha=0.65`, `pop_weight=0.40`이다. 팀 기본 ItemKNN보다 Recall@20이 약 34.6% 상대 개선되었고, popularity baseline의 약 2.01배다. BPR-MF는 학습 loss는 감소했지만 sparse한 데이터에서 쉬운 음수를 주로 학습하고 인기 후보의 상위 순위를 충분히 확보하지 못해 단독 모델로는 사용하지 않는다.

같은 최종 설정의 temporal split Recall@20은 **0.03493**으로, 기존 temporal ItemKNN 0.02403보다 높았다. 따라서 random split에만 과도하게 맞춘 설정은 아니지만, 실제 leaderboard와 어느 split이 더 가까운지는 진단 제출로 확인해야 한다.

### 실행 방법

```bash
ssh linux-codex
cd /home/chan/DataScience/DataMining_TeamProject
source /home/chan/.venvs/datamining-team/bin/activate

# 최종 설정의 local validation만 실행
python scripts/zobbo0408_hybrid.py --no-submit

# 좁은 설정 탐색
python scripts/zobbo0408_hybrid.py --tune --no-submit

# validation 후 full train으로 Kaggle 제출 파일 생성
python scripts/zobbo0408_hybrid.py
```

### 생성 및 검증된 제출 파일

- 경로: `/home/chan/DataScience/DataMining_TeamProject/submissions/1109_2225_zobbo0408_hybrid.csv`
- 사용자 36,043명 전원 포함
- 컬럼 `user_id`, `item_id` 정확함
- 사용자마다 20개 추천, 내부 중복 0개
- 아이템 ID 범위 오류 0개
- train seen-item 중복 추천 0개
- 코드는 현재 데스크톱의 `zobbo0408` 브랜치 작업 디렉토리에만 있으며 commit·push하지 않았다.

### 다음 개선 우선순위

1. 현재 hybrid 제출의 Kaggle Recall@20을 확인하고 `EXPERIMENTS.md`에 기록한다.
2. 진단 제출 결과로 random/temporal 중 주 검증 방식을 결정한다.
3. L12 방식의 title·categories·store TF-IDF content score를 현재 hybrid와 결합한다.
4. LightGCN 또는 SLIM을 같은 split에서 비교하고, 검증된 모델끼리 rank ensemble한다.

## 18. Ordering Artifact 모델 개발

- 코드: `scripts/zobbo0408_ordering_hybrid.py`
- `train_reviews.jsonl`은 사용자별 interaction이 연속된 block으로 저장되어 있다.
- 파일상 사용자 block 순서를 구한 뒤, 앞뒤로 가까운 사용자의 학습 아이템을 추가 추천 신호로 사용한다.
- 최종 점수는 `ItemKNN + 0.4 × popularity + artifact_weight × ordering score`이다.
- Ordering Artifact는 일반화되지 않는 대회 전용 특징이므로 반드시 일반 추천 모델과 분리해 보고서에 기록한다.

### 예비 실험 결과와 코드 조정

| 설정 | Random Recall@20 |
|---|---:|
| Artifact 미사용 hybrid | 0.04558 |
| `window=1`, `artifact_weight=0.10` | 0.04653 |
| `window=2`, `artifact_weight=0.10` | 0.04655 |

Artifact 가중치가 0.5 이상이면 성능이 크게 하락했다. 따라서 기본값은 `window=2`, `artifact_weight=0.10`으로 변경하고, 탐색 범위도 `0.02~0.20`의 작은 값으로 좁혔다. 이후 실험 실행은 사용자가 직접 수행하고 Codex는 코드 수정과 기록만 담당한다.

### 2차 탐색 코드 변경

- `--tune`: `window=(3,5,7,10)`, `decay=(0.5,1.0,1.5)`, `artifact_weight=(0.15~0.40)`을 함께 탐색한다.
- `decay`: 멀리 있는 사용자에게 주는 점수가 얼마나 빠르게 감소하는지 정한다.
- `--tune-direction`: 이전 사용자와 다음 사용자 중 어느 방향이 더 유효한지 비교한다.
- `previous_share=0.0`은 다음 사용자만, `0.5`는 양방향 동일, `1.0`은 이전 사용자만 사용한다.
- 실행과 결과 확인은 사용자가 담당하며, 최적 설정을 전달받은 후 기본값과 실험 기록을 갱신한다.

### Ordering Artifact 최종 로컬 결과

- Random Recall@20: **0.05020**
- 설정: `window=10`, `decay=0.5`, `artifact_weight=0.3`, `previous_share=0.5`
- 방향 탐색 결과 이전·다음 사용자를 동일하게 사용하는 양방향 설정이 가장 좋았다.
- 위 값을 `zobbo0408_ordering_hybrid.py`의 기본값으로 반영했다.

## 19. LightGCN 1차 코드

- 코드: `scripts/zobbo0408_lightgcn.py`
- 사용자와 아이템을 bipartite graph로 구성하고 정규화된 인접 행렬을 만든다.
- 사용자·아이템 ID embedding을 3개 graph layer로 전파하고 각 layer 표현을 평균한다.
- 구매 상품 점수가 미구매 상품보다 높아지도록 BPR loss로 학습한다.
- GPU 학습, early stopping, Random/Temporal split, Recall@20, checkpoint, full-train 및 제출 생성을 지원한다.
- 기본 설정: embedding 64, layer 3, epoch 80, epoch당 interaction 300,000개, learning rate 0.01, regularization 1e-4.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 학습이나 검증을 직접 실행하지 않았다.

### LightGCN 로컬 결과

- Recall@20은 epoch 240에서 **0.03975**로 가장 높았다.
- epoch 260부터 점수가 감소했고 epoch 360에서 early stopping되었다.
- Ordering Hybrid 0.05020보다 낮으므로 LightGCN 단독 제출에는 사용하지 않는다.
- 기본 epoch를 240, 평가 주기를 20, patience를 6으로 갱신했다.

## 20. Ordering Hybrid + LightGCN 앙상블

- 코드: `scripts/zobbo0408_ensemble.py`
- 동일한 random split으로 학습된 LightGCN validation checkpoint를 불러온다.
- Ordering Hybrid와 LightGCN 점수를 사용자별 0~1 범위로 정규화해 결합한다.
- LightGCN 가중치 `0.00~0.50`을 탐색하며, 0.00 결과로 기존 0.05020이 재현되는지 확인한다.
- 제출 생성 시에는 validation checkpoint가 아닌 전체 데이터로 240 epoch 학습한 `_full.pt` checkpoint를 사용해야 한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 앙상블 검증이나 제출 생성을 직접 실행하지 않았다.

### 1차 앙상블 결과

- Ordering Hybrid 단독: 0.05020
- LightGCN 단독: 0.03975
- 앙상블 최고: **0.05228**, `lightgcn_weight=0.40`
- LightGCN이 다른 추천 패턴을 제공해 약 4.1% 상대 향상됐지만 리더보드 최고점과는 차이가 크다.

## 21. Ordering Artifact 확장 탐색

- 기존 최고값이 탐색 경계인 `window=10`, `decay=0.5`에서 나왔으므로 최적점이 범위 밖에 있을 수 있다.
- `zobbo0408_ordering_hybrid.py`에 `--tune-wide`를 추가했다.
- 확장 범위:
  - `window=(10,15,20,30,50,100)`
  - `decay=(0.0,0.25,0.5)`
  - `artifact_weight=(0.15,0.20,0.25,0.30,0.35,0.40,0.50)`
- 확장 탐색 결과로 Ordering Hybrid 기본값을 갱신한 뒤 앙상블 가중치를 다시 탐색한다.

### 확장 탐색 결과

- 최고 Random Recall@20: **0.05270**
- 설정: `window=100`, `decay=0.5`, `artifact_weight=0.4`
- 기존 Artifact 모델 0.05020과 1차 앙상블 0.05228보다 모두 높다.
- 위 값을 Ordering Hybrid와 앙상블 코드의 기본값으로 반영했다.
- 다음 단계는 새 설정에서 이전/다음 사용자 방향을 다시 확인한 후 LightGCN 가중치를 재탐색하는 것이다.

### 확장 Artifact 기반 앙상블 결과

- 방향 탐색은 `previous_share=0.5`가 0.05270으로 가장 높아 양방향 동일 설정을 유지했다.
- 새 Ordering Hybrid와 LightGCN 앙상블 최고점은 **0.05483**이다.
- 최적 LightGCN 가중치는 `0.30`이며 앙상블 코드 기본값으로 반영했다.
- 다음 큰 개선 후보는 mini-batch 학습을 적용한 LightGCN v2와 상품 메타데이터 기반 content model이다.

## 22. LightGCN v2

- 코드: `scripts/zobbo0408_lightgcn_v2.py`
- v1은 epoch당 optimizer update가 1회였지만 v2는 기본 20회 수행한다.
- 기본 구조는 embedding 64, graph layer 2, epoch 60, batch 8,192, learning rate 0.001이다.
- 1 epoch에서 163,840개의 positive interaction을 mini-batch로 샘플링한다.
- BPR loss, L2 regularization, early stopping, checkpoint, full-train 및 제출 생성을 지원한다.
- 앙상블 코드는 가장 최근의 v1 또는 v2 checkpoint를 자동으로 찾도록 수정했다.
- Codex는 사용자의 요청에 따라 코드를 작성했지만 학습과 검증은 실행하지 않았다.

### LightGCN v2 결과

- 최고 Random Recall@20은 epoch 40의 0.03249로 v1의 0.03975보다 낮았다.
- Ordering Hybrid와 결합해도 최고 0.05270으로 LightGCN 가중치 0.00이 선택됐다.
- 따라서 v2는 최종 모델에서 제외한다.

## 23. RP3beta

- 코드: `scripts/zobbo0408_rp3beta.py`
- 사용자→상품→사용자→상품의 3-step transition을 이용한 graph recommender다.
- `alpha`는 transition 확률 강조 정도, `beta`는 인기 상품 감점 정도, `topk`는 아이템별로 유지할 이웃 수다.
- `--tune`은 alpha `(0.7,1.0,1.3)`, beta `(0.3,0.6,0.9)`, topK `(50,100,200)`을 탐색한다.
- seen-item 제거, 동일 Recall@20 검증, full-train 및 제출 생성을 지원한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### RP3beta 1차 결과 및 확장

- 최고 Random Recall@20: 0.03591
- 설정: `alpha=0.7`, `beta=0.3`, `topk=200`
- 모든 최적값이 탐색 경계에 있어 `--tune-wide`를 추가했다.
- 확장 범위는 alpha `(0.3,0.5,0.7)`, beta `(0.0,0.1,0.2,0.3)`, topK `(200,500,1000)`이다.
- 확장 결과 이후 Ordering Hybrid와의 앙상블 가능성을 판단한다.

### RP3beta 확장 결과 및 세부 탐색

- 확장 탐색 최고 Random Recall@20: **0.04858**
- 설정: `alpha=0.5`, `beta=0.2`, `topk=1000`
- `topk`가 탐색 상한에서 선택되어 `--tune-fine`을 추가했다.
- 세부 범위는 alpha `(0.4,0.5,0.6)`, beta `(0.15,0.20,0.25)`, topK `(750,1000,1500,2000)`이다.

### RP3beta 세부 결과

- 최고 Random Recall@20: **0.04883**
- 설정: `alpha=0.4`, `beta=0.25`, `topk=1000`
- 확장 결과 0.04858 대비 개선이 작아 RP3beta 단독 조정은 종료한다.
- 위 설정을 RP3beta 코드의 기본값으로 반영했다.

## 25. Ordering Hybrid + RP3beta 앙상블

- 코드: `scripts/zobbo0408_rp3_ensemble.py`
- Ordering Hybrid 0.05270과 RP3beta 0.04883의 사용자별 점수를 각각 0~1로 정규화해 결합한다.
- RP3beta 가중치 `(0.00~1.00)`을 탐색하며 0.00에서 Ordering 기준점 0.05270이 재현돼야 한다.
- 앙상블 결과가 확인되기 전에는 제출 파일을 만들지 않는다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### RP3beta 앙상블 결과

- 최고 Random Recall@20: **0.05345**
- 최적 RP3beta 가중치: `0.30`
- Ordering 단독 0.05270 대비 0.00075 상승했다.
- LightGCN v1 앙상블 0.05483보다는 낮지만 추천 패턴이 달라 3모델 앙상블 후보로 유지한다.
- 다음 단계는 Ordering + LightGCN v1 + RP3beta의 2차원 가중치 탐색이다.

## 26. 3모델 앙상블

- 코드: `scripts/zobbo0408_triple_ensemble.py`
- 구성: Ordering Hybrid + LightGCN v1 + RP3beta
- LightGCN v2는 성능이 낮아 자동 선택에서 제외한다.
- LightGCN 가중치 `(0.00~0.50)` 8개와 RP3beta 가중치 `(0.00~0.40)` 8개를 조합한 64개 설정을 탐색한다.
- 기준 설정 `(0,0)`에서 Ordering Hybrid 0.05270, `(0.30,0)` 부근에서 기존 LightGCN 앙상블 0.05483이 재현되는지 확인한다.
- 제출 시에는 전체 데이터로 학습한 LightGCN v1 `_full.pt` checkpoint가 필요하다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### 3모델 앙상블 결과

- 최고 Random Recall@20: **0.05497**
- 설정: `lightgcn_weight=0.35`, `rp3_weight=0.00`
- RP3beta가 최종 조합에서 제외되어 Ordering+LightGCN v1의 미세 조정만 효과가 있었다.
- interaction 기반 모델들의 추천 정보가 많이 겹친다고 판단해 RP3beta 및 3모델 확장은 종료한다.

## 27. 상품 메타데이터 TF-IDF Content 모델

- 코드: `scripts/zobbo0408_content_tfidf.py`
- 대회가 제공한 `title`, `main_category`, `categories`, `store`, `features`만 사용한다.
- 제목·카테고리·판매처는 중요한 구조 정보이므로 문서 안에서 두 번 반복해 가중한다.
- TF-IDF word 1~2 gram, 최대 60,000개 특징을 만든다.
- 사용자가 학습 fold에서 구매한 상품 특징을 합쳐 사용자 content profile을 구성한다.
- cosine similarity로 사용자와 전체 상품의 유사도를 계산하고 seen-item을 제외한다.
- 먼저 단독 Recall@20을 측정하고, 성능이 낮더라도 추천 다양성이 있으면 Ordering+LightGCN 앙상블에 추가한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### TF-IDF 단독 결과

- TF-IDF 특징 수: 60,000개
- sparse non-zero 특징: 3,588,911개
- Random Recall@20: **0.02981**
- ID 기반 협업 필터링보다 단독 성능이 낮다. 상품 텍스트가 실제 동시 구매 패턴을 충분히 설명하지 못한 것으로 해석한다.
- 단독 모델로는 사용하지 않지만 기존 앙상블과 다른 content 신호이므로 작은 가중치의 앙상블 효과를 한 번 확인한다.
- 앙상블 효과도 없으면 TF-IDF는 실패 실험으로 기록하고 BM25 ItemKNN으로 이동한다.

## 28. 단계별 후속 모델 로드맵

현재 최고 local Recall@20은 Ordering+LightGCN v1의 0.05497이다. 다음 모델은 한 번에 하나씩 추가하고 단독 성능과 앙상블 성능을 모두 기록한다.

1. **TF-IDF Content 앙상블**: 현재 작성한 메타데이터 모델의 새로운 추천 신호가 기존 앙상블을 개선하는지 확인한다.
2. **BM25 ItemKNN**: 활동량이 많은 사용자와 인기 상품의 영향을 낮춰 기존 ItemKNN을 직접 개선한다.
3. **Implicit ALS**: 사용자·아이템 잠재요인을 confidence-weighted matrix factorization으로 학습한다. BPR과 다른 목적함수를 사용한다.
4. **SLIM ElasticNet**: 각 상품을 다른 상품들의 sparse linear combination으로 학습한다. item-item 모델 중 강력하지만 CPU 학습 시간이 길 수 있다.
5. **MultVAE**: 사용자의 전체 구매 벡터를 복원하는 VAE 기반 implicit 추천 모델로 비선형 취향을 학습한다.
6. **SASRec**: timestamp 순서로 다음 상품을 예측해 순차적 구매 패턴을 활용한다. random/temporal split을 모두 비교한다.
7. **사전학습 텍스트 임베딩 Hybrid**: 제공된 상품 title·category·feature만 공개 사전학습 텍스트 모델로 임베딩해 협업 필터링과 결합한다.
8. **후보 생성 및 재정렬**: 각 모델의 Top-100 후보를 모은 뒤 모델 점수, 인기, 최신성, 카테고리 선호, Ordering 특징으로 최종 Top-20을 재정렬한다.

### 보고서 구성 원칙

- ItemKNN 계열 개선 → 잠재요인 모델 → 비선형 모델 → 순차 모델 → 콘텐츠 결합 → 재정렬 순으로 발전 과정을 설명한다.
- 각 단계에서 추가 정보, 기대 효과, local 점수, Kaggle 점수, 실패 원인을 표로 남긴다.
- 단독 점수가 낮아도 앙상블에 기여하면 추천 다양성의 효과로 분석한다.

## 29. Ordering + LightGCN v1 + TF-IDF 앙상블

- 코드: `scripts/zobbo0408_content_ensemble.py`
- 현재 최고 기반 모델을 `Ordering + LightGCN v1(weight=0.35)`로 고정한다.
- TF-IDF content 가중치만 `(0.00~0.40)` 범위에서 탐색해 콘텐츠 정보의 순수한 효과를 측정한다.
- content weight 0.00에서 현재 최고 기준점 0.05497이 재현돼야 한다.
- 개선이 없으면 TF-IDF 실험을 종료하고 BM25 ItemKNN으로 이동한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### TF-IDF 앙상블 1차 결과

- 기준점: 0.05497
- 최고 Random Recall@20: **0.06443**
- 최적 content weight: `0.40`
- 약 17.2% 상대 향상으로 현재까지 가장 큰 단일 개선이다.
- TF-IDF 단독 성능은 낮지만 협업 필터링이 놓친 상품 의미 정보를 보완해 앙상블에서 큰 효과를 냈다.
- 최고값이 탐색 상한에서 나와 `--tune-wide`를 추가하고 content weight `(0.40~2.00)`을 확인한다.

### TF-IDF 앙상블 확장 결과

- 최고 Random Recall@20: **0.06564**
- 최적 content weight: `0.60`
- 0.75부터 성능이 감소하고 2.0에서는 0.05100까지 하락해 최적점이 확인됐다.
- content weight 0.60을 코드 기본값으로 반영했다.

## 30. BM25 ItemKNN

- 코드: `scripts/zobbo0408_bm25_itemknn.py`
- item-user 행렬에 BM25 가중치를 적용해 활동량이 많은 사용자와 인기 상품의 편향을 완화한다.
- BM25 가중 행렬을 cosine 정규화한 뒤 item-item similarity를 계산하고 행별 Top-K만 유지한다.
- 탐색 범위: `k1=(10,50,100)`, `b=(0.3,0.6,0.9)`, `topk=(100,300,500)`.
- 단독 성능 확인 후 Ordering+LightGCN+Content 앙상블에 추가할지 결정한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### BM25 1차 구현 문제와 수정

- 최초 결과는 `k1`, `b`가 달라도 Top-K별 점수가 완전히 동일했다.
- 원인: 모든 interaction 값이 1인 상태에서 BM25가 만든 item-row 배율을 L2 행 정규화가 다시 제거했다.
- 이로 인해 `k1`과 `b`의 효과가 사라지고 사용자 IDF만 남았다.
- BM25 가중 행렬의 L2 정규화를 제거해 행 배율이 item-item dot-product에 반영되도록 수정했다.
- 최초 최고점 0.02731은 잘못된 설계의 결과이므로 모델 비교용 최종 점수로 사용하지 않는다.

### BM25 수정 후 1차 결과와 확장

- 수정 후 최고 Random Recall@20: **0.03136**
- 설정: `k1=10`, `b=0.3`, `topk=500`
- 최고값이 k1·b 하한과 topK 상한에서 나와 `--tune-wide`를 추가했다.
- 확장 범위: k1 `(1,5,10)`, b `(0.0,0.1,0.2,0.3)`, topK `(500,1000,2000)`.
- 단독 성능이 낮으므로 확장 후 개선이 작으면 BM25 실험을 종료한다.

### BM25 확장 결과 및 Top-K 상한 실험

- 확장 최고 Random Recall@20: **0.04733**
- 설정: `k1=1`, `b=0.10`, `topk=2000`
- 같은 설정에서 topK가 500→1000→2000으로 증가할수록 0.04653→0.04720→0.04733으로 상승했다.
- `--tune-topk`를 추가해 k1=1, b=0.10을 고정하고 topK `(2000,3000,5000,10000,19546)`을 비교한다.
- 전체 similarity의 non-zero 개수도 출력해 Top-K 증가가 실제 이웃 수를 늘리는지 확인한다.

### BM25 Top-K 상한 결과

- similarity non-zero: 9,388,536개
- 최고 Random Recall@20: **0.04761**
- 설정: `k1=1`, `b=0.10`, `topk=19546`
- topK 3000의 0.04756에서 전체 이웃의 0.04761까지 상승 폭은 0.00005에 불과해 사실상 포화됐다.
- 추가 Top-K 탐색은 종료하고 최고 설정을 BM25 앙상블 실험에 사용한다.
- 앙상블에서도 개선이 없으면 BM25를 종료하고 Implicit ALS로 이동한다.

## 31. BM25 포함 최종 기반 앙상블

- 코드: `scripts/zobbo0408_bm25_ensemble.py`
- 기준 모델은 Ordering + LightGCN v1 + TF-IDF(content weight 0.60), local Recall@20 0.06564다.
- BM25 단독 최적값은 k1=1, b=0.10으로 고정한다.
- Top-K 전체 사용이 반드시 최선은 아니므로 `(3000,5000,19546)`을 앙상블 안에서 다시 비교한다.
- BM25 가중치 `(0.00~0.40)`을 함께 탐색한다.
- Top-K는 최종 추천 수가 아니라 상품별 similarity 이웃 수이며, 너무 크면 약한 관계와 잡음이 추가될 수 있다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### BM25 앙상블 결과

- 기준점 0.06564에서 BM25 가중치가 0.00일 때 최고점이 유지됐다.
- 모든 양수 가중치에서 성능이 감소했으므로 BM25는 최종 앙상블에서 제외한다.
- Top-K 3000, 5000, 19546의 차이도 거의 없어 추가 탐색을 종료한다.

## 32. Implicit ALS

- 코드: `scripts/zobbo0408_als.py`
- MIT 라이선스의 `implicit` 패키지를 사용한다.
- confidence-weighted implicit matrix factorization으로 사용자·아이템 잠재요인을 교대로 학습한다.
- 기본값: factors 64, regularization 0.01, iteration 30, confidence 20.
- BPR과 LightGCN과 목적함수가 달라 새로운 추천 신호를 제공할 가능성이 있다.
- 먼저 단독 성능을 확인하고 이후 현재 최고 Content 앙상블에 결합한다.
- Codex는 코드를 작성했지만 패키지 설치·학습·검증을 실행하지 않았다.

### ALS 1차 결과 및 탐색 계획

- 설치 버전: `implicit 0.7.3`
- 기본 설정 Random Recall@20: **0.04064**
- LightGCN v1 0.03975보다 약간 높아 앙상블 후보로 유지한다.
- OpenBLAS 12-thread 중첩 경고를 막기 위해 학습 중 BLAS thread를 1개로 제한하도록 수정했다.
- `--tune`에서 factors `(32,64,128)`, regularization `(0.01,0.05,0.1)`, confidence `(10,20,40)`을 탐색한다.
- 최적 ALS를 현재 최고 Ordering+LightGCN+TF-IDF 앙상블과 결합한다.

### ALS 탐색 결과

- 최고 Random Recall@20: **0.04212**
- 설정: factors 32, regularization 0.01, confidence 20, iterations 30
- factors 64·128보다 32가 높아 이 데이터에서는 작은 잠재공간이 더 적합했다.
- 위 설정을 ALS 기본값으로 반영했다.

## 33. ALS 포함 Content 앙상블

- 코드: `scripts/zobbo0408_als_ensemble.py`
- 기준 모델은 Ordering + LightGCN v1 + TF-IDF, local Recall@20 0.06564다.
- ALS 최적 설정을 고정하고 ALS weight `(0.00~0.40)`만 탐색한다.
- weight 0.00에서 기준점 0.06564가 재현돼야 한다.
- 개선이 없으면 ALS를 종료하고 SLIM 또는 MultVAE로 이동한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### ALS 앙상블 결과

- 기준점: 0.06564
- 최고 Random Recall@20: **0.06661**
- 최적 ALS weight: `0.15`
- 절대 0.00097, 상대 약 1.48% 향상으로 큰 폭은 아니지만 일관된 보완 효과가 있었다.
- ALS weight 0.15를 코드 기본값으로 반영하고 최종 후보에 유지한다.
- 첫 실행 오류는 두 명령이 `--no-submitpython`으로 붙어서 발생했으며, 두 번째 실행은 정상 완료됐다.

## 34. MultVAE

- 코드: `scripts/zobbo0408_multvae.py`
- 사용자의 전체 implicit 구매 벡터를 입력받아 전체 상품 분포를 복원하는 variational autoencoder다.
- 구조: item 19,547 → hidden 600 → latent 200 → hidden 600 → item 19,547.
- multinomial reconstruction loss와 KL divergence를 사용하고 KL annealing을 적용한다.
- 기본값: dropout 0.5, batch 256, epoch 40, learning rate 0.001, anneal cap 0.2.
- GPU 학습, early stopping, checkpoint, full-train 및 제출 생성을 지원한다.
- 비선형 사용자 취향을 학습하므로 ALS·LightGCN과 다른 앙상블 신호를 기대한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### MultVAE 단독 결과

- 최고 Random Recall@20: **0.03704**, epoch 5
- epoch 10부터 점수가 하락해 빠른 과적합이 나타났다.
- 단독 성능은 ALS·LightGCN보다 낮지만 비선형 추천 신호의 앙상블 기여를 한 번 확인한다.

## 35. MultVAE 포함 앙상블 검증

- 코드: `scripts/zobbo0408_multvae_ensemble.py`
- 기준 모델은 Ordering + LightGCN v1 + TF-IDF + ALS, local Recall@20 0.06661이다.
- MultVAE validation checkpoint를 불러와 weight `(0.00~0.40)`을 탐색한다.
- weight 0.00에서 기준점 0.06661이 재현돼야 한다.
- 개선이 없으면 MultVAE를 종료하고 다음 모델로 이동한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### MultVAE 앙상블 결과

- 기준점 0.06661에서 MultVAE weight `0.00`이 최고였다.
- 모든 양수 가중치에서 성능이 감소했으므로 MultVAE를 최종 앙상블에서 제외한다.
- 단독 과적합과 앙상블 실패를 확인했으므로 추가 하이퍼파라미터 탐색은 중단한다.
- 다음 단계는 가장 큰 개선을 만든 Content 모델을 title·category·store·문자 n-gram으로 분리해 발전시키는 것이다.

## 36. SLIM ElasticNet

- 코드: `scripts/zobbo0408_slim.py`
- 각 target item을 나머지 상품들의 sparse positive ElasticNet 조합으로 학습한다.
- 기본값: alpha `1e-4`, l1 ratio `0.1`, similarity topK `100`, max iteration `100`.
- 상품 19,547개에 대해 개별 모델을 학습하므로 기존 모델보다 매우 느릴 수 있다.
- 500개마다 경과시간과 남은 예상시간을 출력하고 validation/full similarity를 `.npz`로 저장한다.
- `--target-limit`은 실행 속도와 오류 확인용이며 일부 상품만 학습하므로 해당 Recall은 정식 결과로 사용하지 않는다.
- 전체 학습 결과가 확인된 뒤 현재 최고 앙상블에 추가할지 결정한다.
- Codex는 코드를 작성했지만 사용자의 요청에 따라 실행하지 않았다.

### SLIM 전체 학습 실행

- 시작 시각: 2026-11-17 23:01 KST
- tmux 세션: `zobbo_slim`
- 실행: 전체 19,547개 상품, validation only (`--no-submit`)
- 로그: `/home/chan/DataScience/DataMining_TeamProject/outputs/zobbo0408_slim_training.log`
- Codex는 학습 프로세스를 임의로 조작하지 않고 이후 로그를 읽기 전용으로 확인한다.

### SLIM 결과

- 전체 19,547개 상품 학습 완료, 약 4.6분 소요
- similarity non-zero: 1,954,331개
- Random Recall@20: **0.02686**
- 설정: alpha 0.0001, l1 ratio 0.1, topK 100
- 현재 최고 모델과 차이가 커 단독 사용은 부적합하다. 하이퍼파라미터 조정 또는 종료 여부를 다음 단계에서 판단한다.

## 37. SLIM 앙상블 검증

- 코드: `scripts/zobbo0408_slim_ensemble.py`
- 저장된 validation similarity를 재사용하므로 SLIM을 다시 학습하지 않는다.
- 기준 모델은 Ordering + LightGCN v1 + TF-IDF + ALS, local Recall@20 0.06661이다.
- SLIM 단독 성능이 낮으므로 weight `(0.000~0.200)`의 작은 범위만 탐색한다.
- weight 0에서 기준점이 재현되고 양수 가중치가 개선을 만들지 못하면 SLIM을 종료한다.
- Codex는 코드를 작성했지만 실행하지 않았다.

### SLIM 앙상블 결과

- 기준점 0.06661 대비 최고 **0.06665**, SLIM weight `0.08`이었다.
- 절대 향상은 0.00004로 검증 오차 수준이므로 최종 구성에서는 우선 제외한다.

## 38. 누락 정보 보완 모델 5종 (코드 작성, 미실행)

2026-11-18 기준 다음 코드를 `zobbo0408` 작업 폴더의 `scripts/`에 작성했다. 사용자의 지시에 따라 학습 및 문법 검사는 실행하지 않았다.

### 38.1 시간 흐름: SASRec

- 코드: `scripts/zobbo0408_sasrec.py`
- `timestamp` 순으로 사용자 구매 이력을 정렬하고 Transformer의 causal attention으로 다음 상품을 예측한다.
- 기본 구조: embedding 64, sequence length 50, 2 layers, 2 heads.
- 시간 모델의 성격에 맞게 기본 검증은 temporal split이며 random split도 선택 가능하다.
- GPU 학습, early stopping, checkpoint 및 full-data 제출 생성을 지원한다.

### 38.2 리뷰 내용: Review-TFIDF

- 코드: `scripts/zobbo0408_review_tfidf.py`
- `train_reviews.jsonl`을 행 순서가 아니라 `(user_id, item_id)`로 안전하게 결합한다.
- 리뷰 제목과 본문으로 상품 언어 벡터를 만들고, 구매 인증·도움 투표·평점을 사용자 프로필 가중치에 반영한다.
- validation interaction의 리뷰는 feature 구축에서 제외해 정답 텍스트 누수를 막는다.
- word 또는 character TF-IDF를 선택할 수 있다.

### 38.3 이미지: Image-SimCLR

- 코드: `scripts/zobbo0408_image_simclr.py`
- `item_meta.jsonl`에 제공된 MAIN 이미지 URL만 내려받아 사용한다.
- 외부 데이터셋과 사전학습 가중치를 사용하지 않고 작은 CNN을 SimCLR 방식으로 처음부터 학습한다.
- 상품 이미지 임베딩의 평균으로 사용자 시각 취향을 만들고 cosine similarity로 추천한다.
- 이미지 다운로드와 학습을 분리할 수 있도록 `--prepare-only`, `--skip-download`를 지원한다.
- 실행 전에 대회 Rules에서 제공 URL 이미지 다운로드가 허용 범위인지 다시 확인한다.

### 38.4 상세 메타데이터: Metadata Two-Tower

- 코드: `scripts/zobbo0408_metadata_tower.py`
- 범주형 정보: main category, leaf category, store/brand, department.
- 수치형 정보: price, average rating, rating count, title/features/description 길이.
- 사용자 ID tower와 상품 ID+metadata tower를 BPR loss로 GPU 학습한다.
- 제공된 `average_rating`, `rating_number`가 전체 원본 통계일 수 있어 보고서에는 local validation 해석상의 한계를 기록한다.

### 38.5 모델 간 상호작용: Score Reranker

- 코드: `scripts/zobbo0408_score_reranker.py`
- 현재 4개 모델(Ordering Hybrid, LightGCN, TF-IDF, ALS)의 개별 점수와 모든 두 모델 점수 곱을 입력한다.
- 사용자 이력 수, 평균/표준편차 평점, 활동 기간, 최근성도 함께 사용한다.
- 각 모델의 후보 Top-200 합집합을 작은 MLP로 재정렬한다.
- validation 사용자를 gate-train/gate-test로 절반 분리해 같은 사용자로 학습하고 평가하는 누수를 피한다.
- 최종 점수와 함께 candidate recall을 반드시 확인한다. 후보 recall이 낮으면 재랭커만으로 회복할 수 없다.

### 실행 순서 원칙

- 다섯 모델을 동시에 앙상블하지 않고 단독 검증을 차례로 수행한다.
- 권장 순서: SASRec → Review-TFIDF → Metadata Two-Tower → Image-SimCLR → Score Reranker.
- 각 단계의 단독 성능과 기존 0.06661 앙상블에 추가했을 때의 성능을 별도로 기록한다.

## 39. 누락 정보 보완 모델 실험 로그 (2026-11-18)

모든 로그는 원격 `outputs/feature5_logs/`에 저장했다. 아래 값은 Kaggle 점수가 아니라 local validation Recall@20이다.

### 39.1 SASRec

- temporal 기본형: dim 64, max length 50, 2 layers, 2 heads.
- 최초 결과 0.00055는 이후 NaN 점수 문제가 발견되어 **무효 처리**한다.
- 확장형: random split, dim 128, max length 100, 2 layers, 4 heads.
- 확장형 결과 0.00049도 같은 NaN 문제로 **무효 처리**한다.
- 원인: right-aligned padding과 causal attention의 결합으로 완전히 masking된 attention row가 NaN을 만들었다.
- 수정: sequence를 left-align하고 각 사용자의 마지막 실제 token 위치에서 점수를 계산하며 non-finite 점수를 즉시 오류 처리한다.
- 수정된 SASRec는 아직 재학습하지 않았다.
- 로그: `01_sasrec_temporal.log`, `08_sasrec_d128_random.log`.

### 39.2 Review-TFIDF

- word 1-2 gram, 검증 interaction 리뷰 제외, verified/helpful/rating 가중 사용자 프로필.
- 100,000 features: **0.03324**.
- 30,000 features: **0.03375** (현재 최고).
- 10,000 features: **0.03372**.
- 특징을 지나치게 늘리면 희귀 표현 잡음이 증가했다. 30,000에서 상한을 확인했다.
- 로그: `02_review_word.log`, `07_review_word30k.log`, `10_review_word10k.log`.

### 39.3 Metadata Two-Tower

- dim 64, 100 epochs: 최고 **0.02054**, epoch 100으로 탐색 경계에 위치.
- dim 64, 200 epochs: 최고 **0.02117**, epoch 190.
- dim 128, 200 epochs: 최고 **0.02199**, epoch 170 (현재 최고).
- epoch 200에서 0.02156으로 하락해 학습 기간 상한을 확인했다.
- 로그: `03_metadata_default.log`, `04_metadata_e200.log`, `06_metadata_d128.log`.

### 39.4 Image-SimCLR

- 제공 이미지 URL만 사용했으며 외부 데이터/사전학습 가중치는 사용하지 않았다.
- 19,547개 중 19,192개 이미지 확보(98.2%), 355개 누락.
- dim 128, batch 256, 40 epochs: **0.00164**.
- dim 128, batch 256, 80 epochs: **0.00169**.
- epoch를 두 배로 늘려도 향상은 0.00005에 불과해 이미지 모델의 상한으로 판단한다.
- 로그: `05_image_download.log`, `09_image_simclr_default.log`, `13_image_simclr_e80.log`.

### 39.5 Score Reranker

- 현재 강한 4개 모델(Ordering Hybrid, LightGCN, TF-IDF, ALS)의 점수와 점수 곱, 사용자 이력 특징을 MLP에 입력했다.
- validation 사용자를 gate-train 18,021명 / gate-test 18,022명으로 분리했다.
- 후보 200: candidate Recall 0.32182, 최종 **0.06880**.
- 후보 500: train candidate Recall 0.46023, test candidate Recall 0.46211, 같은 test user 기준 기존 가중합 0.06761 → reranker **0.06815**.
- 후보를 500으로 늘리면 정답 후보는 늘지만 잡음도 증가해 최종 성능은 후보 200보다 낮았다.
- 현재 최적 조건은 candidate 200, negatives per positive 20, MLP epoch 10.
- 로그: `12_reranker_k200_cached.log`, `14_reranker_k500.log`.

### 39.6 신규 5모델 최종 앙상블 준비 상태

- 코드: `scripts/zobbo0408_feature5_ensemble.py`.
- SASRec, Review-TFIDF, Image-SimCLR, Metadata Two-Tower 점수를 후보로 만들고 Score Reranker가 비선형 결합한다.
- 최적 단독 결과를 자동 선택한다: random SASRec checkpoint, Review 30,000 features, 최고 metadata checkpoint, 최종 이미지 임베딩.
- 최초 실행은 SASRec 점수가 전부 NaN이라 MLP loss도 NaN이 되어 무효 처리했다.
- SASRec padding 오류를 수정했고, 최종 앙상블은 `padding_fix=True`인 새 checkpoint만 선택하도록 변경했다.
- 수정된 SASRec 재학습 후 최종 앙상블을 다시 실행해야 한다.
- 권장 조건: candidate K 200, MLP epoch 10, negatives 20.

### 수정 후 최종 결과

- 수정된 SASRec: random split, dim 64, max length 50, 2 layers, 2 heads.
- SASRec 최고: **0.02097**, epoch 1. 이후 성능이 계속 하락해 epoch 20에서 early stopping했다.
- 신규 4개 정보 모델의 후보를 Score Reranker로 결합했다.
- 조건: candidate K 200, negatives 20, MLP epoch 10.
- train candidate Recall@200: 0.23646, test candidate Recall@200: 0.23599.
- 동일 평가 사용자에서 Review-TFIDF 단독: 0.03375.
- 신규 5모델 최종 앙상블: **0.04227** (평가 사용자 18,022명).
- 리뷰 단독보다 개선됐지만 기존 강한 4모델 앙상블 0.06661 및 기존 점수 재랭커 0.06880보다 낮다.
- 결론: 신규 신호들은 보조 후보로는 의미가 있지만 이들만 결합한 모델은 최종 후보에서 제외한다. 다음 단계는 기존 최고 재랭커에 Review/SASRec/Metadata를 작은 보조 특징으로 추가하는 실험이다.
- 로그: `16_sasrec_fixed.log`, `17_feature5_ensemble_fixed.log`.

## 40. 기존 최고 모델 + 신규 보조 특징 강화 재랭커

- 코드: `scripts/zobbo0408_enhanced_reranker.py`.
- 작성만 완료했으며 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.
- 후보 생성은 기존 강한 4모델(Ordering Hybrid, LightGCN, item metadata TF-IDF, ALS)만 담당한다.
- 약한 신규 모델이 후보 품질을 떨어뜨리지 않도록 Review-TFIDF, 수정된 SASRec, Metadata Two-Tower는 재정렬 특징으로만 사용한다.
- 입력 특징: 7개 모델 점수, 기존 4모델 간 곱 6개, 기존 모델과 보조 모델 간 곱 12개, 사용자 이력 특징 5개(총 30개).
- validation 사용자를 gate-train/gate-test로 분리해 동일 사용자 학습·평가 누수를 방지한다.
- 기존 가중합과 강화 재랭커 점수를 같은 18,022명에서 함께 출력한다.
- 기본 조건: candidate K 200, Review 30,000 features, negatives 20, MLP epoch 10.
- non-finite 입력을 즉시 오류 처리하고 gradient clipping을 적용한다.

### 강화 재랭커 결과

- candidate Recall@200: 0.32182.
- 같은 18,022명 기준 기존 가중합: 0.06761.
- Enhanced Reranker: **0.07013**.
- 절대 +0.00252, 상대 약 +3.73% 개선으로 현재 local validation 최고다.
- pairwise softplus loss는 무작위 순위 수준 약 0.693에서 0.58889 → 0.50737로 감소했다.
- epoch 10에서도 loss가 완만하게 감소하므로 20~30 epoch 확장 실험 가치가 있다.
- 단, loss 감소가 Recall 상승을 보장하지 않으므로 epoch별 holdout loss 또는 Recall 기반 early stopping을 추가하는 것이 안전하다.
- 로그: `18_enhanced_reranker.log`.

### 20 epoch 확장 결과

- pairwise loss 최저: epoch 19의 0.50334, epoch 20에서 0.50404로 소폭 반등했다.
- Enhanced Reranker Recall@20: **0.07030**.
- 10 epoch 0.07013 대비 절대 +0.00017로 개선 폭이 매우 작다.
- 학습은 사실상 수렴 구간이며 추가 epoch보다 새로운 후보 모델 탐색이 효율적이다.
- 현재 강화 재랭커 권장 epoch는 19~20이며, 향후 코드는 validation loss 기반 early stopping과 best checkpoint 복원을 적용한다.

## 41. Low-Rank EASE

- 코드: `scripts/zobbo0408_ease.py`.
- 작성만 완료했으며 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.
- 정확한 EASE는 19,547×19,547 dense 역행렬과 큰 연산량이 필요하므로 RTX 3060/일반 RAM 환경에 부담이 크다.
- Truncated SVD와 Woodbury identity로 EASE ridge regression을 저차원 근사한다.
- 기본값: rank 512, regularization 500, randomized SVD iteration 7.
- `--tune`은 regularization 10, 30, 100, 300, 500, 1000, 3000을 비교한다.
- rank 상한은 별도 실행으로 256 → 512 → 1024를 비교한다.
- validation checkpoint `.npz`, full-data 재학습 및 submission 생성을 지원한다.
- 단독 결과가 확인되면 기존 강화 재랭커의 강한 후보 생성 모델로 추가한다.

### Low-Rank EASE 결과

- rank 512의 explained variance: 0.18921.
- regularization별 Recall@20: 10=0.02538, 30=0.02835, 100=0.03503, 300=0.04014, 500=0.04195, 1000=**0.04336**, 3000=0.04295.
- regularization 1000에서 정점을 찍고 3000에서 하락해 넓은 lambda 상한은 확인됐다.
- explained variance가 18.9%로 낮으므로 다음 우선순위는 rank 1024, 필요 시 2048 확장이다.
- rank 확장 후 최적 regularization 주변 700~2000을 세밀하게 탐색한다.
- 현재 단독 성능 0.04336은 ALS 및 여러 단독 모델과 경쟁력이 있어 강화 재랭커 후보 추가 가치가 있다.
- 로그: `20_ease_r512.log`, `21_ease_tune.log`.

### Rank 확장 결과

- rank 1024: explained 0.28975, 최고 **0.04464**, regularization 1000.
- rank 2048: explained 0.43374, 최고 **0.04638**, regularization 500.
- rank 4096: explained 0.62167, 최고 **0.04742**, regularization 500.
- rank 증가에 따라 점수는 계속 상승하지만 2048→4096 향상은 +0.00104로 수익이 감소하고 있다.
- 다음은 rank 8192, regularization 500 단일 조건을 먼저 확인한다. 개선되면 300~700 구간만 세부 탐색한다.
- rank 8192 이후에는 추가 rank 확대보다 기존 강화 재랭커 후보/특징에 EASE를 추가하는 것이 우선이다.
- 주의: rank 4096 실행에서 로그 파일명을 `23_ease_r2048_tune.log`로 다시 사용해 기존 2048 로그가 덮어써졌을 가능성이 있다.

### Rank 8192 결과

- explained variance: 0.83153.
- regularization 500 Recall@20: **0.04788**.
- rank 4096의 0.04742 대비 +0.00046로 향상 폭이 크게 감소했다.
- SVD 시간도 71.8초에서 220.4초로 약 3배 증가했다.
- 결론: rank 확대는 8192에서 종료한다. 다음은 저장된 rank 8192 basis를 재사용해 regularization 300~700을 미세 탐색한 뒤 강화 재랭커에 추가한다.
- 로그: `24_ease_r8192.log`.

### Rank 8192 regularization 미세 탐색 코드

- `scripts/zobbo0408_ease.py`에 `--load-basis`와 `--regularizations` 옵션을 추가했다.
- 저장된 rank 8192 components/singular values를 재사용하므로 220초 SVD를 매번 다시 수행하지 않는다.
- 권장 grid: 250, 300, 350, 400, 450, 500, 600, 700, 850.
- validation basis를 full-data submission에 잘못 사용하는 것을 막기 위해 `--load-basis`와 `--submit` 동시 사용을 금지한다.
- Codex는 코드를 작성했지만 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.

### Rank 8192 미세 탐색 결과

- regularization별 Recall@20: 250=0.04759, 300=0.04783, 350=**0.04810**, 400=0.04798, 450=0.04790, 500=0.04788, 600=0.04750, 700=0.04715, 850=0.04728.
- 최적 조건: rank 8192, regularization 350, Recall@20 0.04810.
- checkpoint: `outputs/1118_115629_zobbo0408_ease_validation.npz`.
- 로그: `25_ease_r8192_fine.log`.

## 42. EASE 포함 강화 재랭커

- `scripts/zobbo0408_enhanced_reranker.py`에 최적 Low-Rank EASE 자동 선택/로딩을 추가했다.
- 강한 후보 모델은 기존 4개 + EASE로 확장됐고, 보조 재정렬 모델은 Review/SASRec/Metadata를 유지한다.
- 입력은 모델 점수 8개, 강한 모델 간 곱 10개, 강한/보조 교차 곱 15개, 사용자 특징 5개로 총 38개다.
- 기존 4모델 가중합은 그대로 baseline으로 계산해 EASE 포함 재랭커의 순수 개선을 비교한다.
- `--ease-mode candidate`: EASE가 후보 생성과 재정렬에 모두 참여한다.
- `--ease-mode feature`: 후보는 기존 4모델만 만들고 EASE는 재정렬 특징으로만 참여한다.
- 기본 batch-users는 EASE 행렬곱 효율을 위해 128로 확대했다.
- Codex는 코드를 작성했지만 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.

### EASE candidate 모드 결과

- 조건: EASE rank 8192/reg 350, candidate K 200, MLP epoch 20.
- train candidate Recall@200: 0.33115, test candidate Recall@200: 0.33350.
- 기존 EASE 미포함 candidate Recall 0.32182 대비 후보 정답 포함률이 상승했다.
- 같은 사용자 기준 기존 가중합: 0.06761.
- EASE 포함 Enhanced Reranker: **0.07057**.
- 이전 최고 0.07030 대비 +0.00027로 작지만 유효한 개선이다.
- loss 최저는 epoch 19의 0.49477이며 epoch 20에서 0.49498로 소폭 반등했다.
- 다음 비교는 EASE를 후보에는 넣지 않고 재정렬 특징으로만 사용하는 `--ease-mode feature`다.
- 로그: `26_ease_enhanced_candidate.log`.

### EASE feature 모드 결과

- train/test candidate Recall@200: 0.31870 / 0.32182로 EASE 미포함 후보와 동일하다.
- 같은 사용자 기준 기존 가중합: 0.06761.
- EASE feature-only Enhanced Reranker: **0.07057**.
- candidate 모드와 최종 Recall이 정확히 같았다.
- EASE를 후보에 추가하면 candidate Recall은 0.33350으로 오르지만 현재 재랭커가 추가 정답 후보를 Top-20 개선으로 전환하지 못했다.
- 동일 성능에서는 계산량과 후보 잡음이 적은 feature 모드를 기본값으로 선택한다.
- Kaggle 제출 여유가 있으면 candidate/feature 두 버전을 별도 제출해 leaderboard 차이를 확인할 수 있다.
- 로그: `27_ease_enhanced_feature.log`.

### 다음 단계 결정

- EASE는 `feature` 모드를 기본 구성으로 확정한다.
- 현재 candidate Recall@200은 0.32182인데 최종 Recall@20은 0.07057이므로 가장 큰 병목은 후보 생성보다 재정렬이다.
- 다음 1순위는 랜덤 negative 중심 pairwise loss를 hard-negative + top-heavy listwise loss로 개선하는 것이다.
- 기존/EASE 점수가 높은 오답 후보를 hard negative로 사용하고 Top-20 상단 오류에 더 큰 가중치를 준다.
- 이후 순서는 시간 감쇠 ItemKNN 후보 추가 → 사용자 활동량별 동적 gating → 시간/평점 가중 LightGCN이다.

## 43. Hard-negative + Listwise 재랭커

- 코드: `scripts/zobbo0408_listwise_reranker.py`.
- EASE feature 모드와 기존 강한 4모델 후보를 유지한다.
- 기존 가중합이 높은 오답 후보 상위 100개를 사용자별 hard negative로 선택한다.
- ListNet 방식으로 정답 아이템 전체에 할당된 확률 질량을 최대화한다.
- 현재 모델이 높게 평가한 오답 상위 20개에는 DCG discount를 적용한 추가 pairwise loss를 사용한다.
- gate-train 사용자 안에서 10%를 내부 validation으로 다시 분리하고 patience 5 early stopping 후 best state를 복원한다.
- 기본값: candidate K 200, hard negatives 100, top negatives 20, hard weight 0.5, 최대 epoch 50, learning rate 0.0005.
- 최종 gate-test 18,022명은 학습과 early stopping에 전혀 사용하지 않는다.
- Codex는 코드를 작성했지만 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.

### Listwise 재랭커 결과 및 실패 분석

- cache group 7,797개, candidate Recall@200 0.31870.
- internal validation loss는 4.27839에서 2.92434까지 감소했고 best epoch는 30이었다.
- 그러나 독립 gate-test Recall@20은 **0.00255**로 붕괴했다.
- 실행 오류가 아니라 hard negative만 사용한 학습 분포와 실제 전체 후보 분포의 불일치다.
- 높은 점수의 어려운 오답만 정답과 구분하도록 학습하면서 기존 모델의 전반적인 순위 구조를 파괴했고, gate-train 내부 loss에는 맞지만 새로운 사용자에게 일반화하지 못했다.
- listwise loss 절대값 약 2.9는 후보 그룹 크기에 영향을 받으므로 기존 pairwise loss 0.49와 직접 비교할 수 없다.
- 이 모델은 폐기하고 기존 EASE feature pairwise 재랭커 0.07057을 유지한다.
- 다음 수정 방향은 random negative를 유지하면서 hard negative를 20~50%만 혼합하고 기존 pairwise loss를 사용하는 것이다.
- 로그: `28_listwise_reranker.log`.

## 44. Random + Hard Negative 혼합 Pairwise 재랭커

- `scripts/zobbo0408_enhanced_reranker.py`에 `--hard-ratio` 옵션을 추가했다.
- 검증된 pairwise softplus loss와 EASE feature 모드는 그대로 유지한다.
- hard negative는 기존 강한 4모델 가중합 + EASE 점수 0.2 가중치로 높은 오답을 선택한다.
- 나머지 negative는 기존처럼 무작위로 선택하고 hard/random 중복은 제거한다.
- 기본 비교: hard ratio 0.25(75% random + 25% hard), 개선 시 0.50을 추가 비교한다.
- `--hard-ratio 0`은 기존 0.07057 모델을 재현하는 호환 모드다.
- Codex는 코드를 작성했지만 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.

### hard ratio 0.25 결과 및 실패 분석

- candidate Recall@200: 0.31870으로 feature-mode 후보는 동일했다.
- pairwise loss: 0.65528 → 0.57615.
- 최종 Recall@20: **0.03692**, 기존 random-negative 모델 0.07057 대비 크게 하락했다.
- Amazon implicit feedback에서는 미관측 상품이 실제 싫어하는 상품이 아니다. 높은 점수의 미관측 상품은 오히려 잠재적인 정답일 가능성이 높다.
- 이를 hard negative로 강하게 학습하면서 유망 후보의 점수를 낮춰 성능이 붕괴했다.
- hard-negative/listwise 계열은 중단하고 random-negative EASE feature 재랭커 0.07057을 유지한다.
- 다음 단계는 학습 loss 조정보다 새로운 일반화 신호인 시간 감쇠 ItemKNN을 단독 검증한다.
- 로그: `29_mixed_negative_025.log`.

## 45. 시간 감쇠 ItemKNN

- 코드: `scripts/zobbo0408_temporal_itemknn.py`.
- 사용자별 마지막 관측 interaction을 기준으로 과거 interaction 가중치를 exponential half-life 방식으로 감소시킨다.
- similarity 학습에는 sqrt(time weight)를 사용해 두 interaction의 geometric recency가 co-occurrence에 반영된다.
- 사용자 scoring profile과 popularity prior에도 시간 가중치를 적용한다.
- half-life 0은 시간 감쇠 없는 binary 기준 모델이다.
- tune grid: half-life 0/30/90/180/365/730/1460일, asymmetric alpha 0.55/0.65/0.75/0.85, popularity weight 0.2/0.4/0.6.
- popularity weight 세 값은 동일한 ItemKNN score를 재사용해 평가 시간을 줄인다.
- random/temporal validation, full-data submission 생성을 지원한다.
- Codex는 코드를 작성했지만 사용자의 지시에 따라 실행 및 문법 검사는 하지 않았다.

### Random split 결과

- 최고: half-life 0(시간 감쇠 없음), alpha 0.55, popularity weight 0.40, Recall@20 **0.04674**.
- half-life 30/90/180/365/730/1460일 최고는 각각 약 0.01316/0.01541/0.02180/0.03017/0.03777/0.04268이었다.
- half-life가 커질수록 성능이 회복되는 이유는 시간 효과가 좋아서가 아니라 모든 interaction 가중치가 다시 1에 가까워져 binary ItemKNN으로 수렴하기 때문이다.
- random holdout에서는 최근 interaction 강조가 정답 생성 방식과 맞지 않아 성능을 크게 떨어뜨린다.
- random 기준으로 half-life 추가 확대는 중단하고 no-decay 모델을 유지한다.
- 다음 확인은 temporal split에서 동일 tune을 실행해 시간 감쇠가 실제 미래 예측에는 유효한지 분리 검증하는 것이다.
- 로그: `30_temporal_itemknn_tune.log`.

### Temporal split 결과

- 시간 감쇠 없음 최고: half-life 0, alpha 0.55, pop weight 0.60, Recall@20 0.03591.
- 시간 감쇠 최고: half-life 1460일, alpha 0.55, pop weight 0.60, Recall@20 **0.03775**.
- temporal 기준 절대 +0.00184로 약한 개선은 존재한다.
- 그러나 최적 half-life가 4년에 가까워 강한 최근성보다 매우 완만한 시간 가중치만 유효하다.
- random split에서는 감쇠가 크게 악화됐으므로 주력 random-validation 앙상블에는 추가하지 않는다.
- 보고서에는 시간 가중치가 평가 분할 방식에 민감하며 일반적인 개선을 보장하지 않는 실험으로 기록한다.
- 시간 감쇠 ItemKNN 실험은 종료한다.
- 로그: `31_temporal_itemknn_temporal_split.log`.

## 24. 성능 목표

- 현재 리더보드 1위 점수: **0.08122**
- 단기 우선 목표: **0.08500**. 현재 1위를 넘기 위한 중간 목표이며 최종 목표는 아니다.
- 최종 목표는 특정 점수로 고정하지 않고, 대회 종료까지 검증 가능한 개선을 지속하며 가능한 최고점을 달성하는 것이다.
- 로컬 validation과 Kaggle leaderboard는 분할 차이로 절대값이 다를 수 있으므로 두 점수를 별도로 기록한다.
- 개선 순서: RP3beta 세부 조정 → Ordering+RP3beta 앙상블 → LightGCN v1 추가 → 메타데이터 content model 추가.

### 단계별 개선 및 보고서 원칙

- 한 번에 하나의 핵심 요소만 변경해 성능 변화의 원인을 설명할 수 있게 한다.
- 모든 단계에서 이전 모델, 변경 내용, 하이퍼파라미터, local Recall@20, Kaggle 점수를 함께 기록한다.
- 성능이 상승하지 않은 실험도 삭제하지 않고 실패 원인과 배운 점을 남긴다.
- 갑작스러운 점수 상승이 발생하면 데이터 누수, Ordering Artifact 영향, validation과 leaderboard 차이를 우선 점검한다.
- Ordering Artifact 기반 개선과 일반 추천 방법론 기반 개선을 분리해서 보고한다.
- 최종 보고서는 `Popularity → ItemKNN → Hybrid → Ordering Artifact → LightGCN/RP3beta → Ensemble → Metadata`의 발전 과정으로 구성한다.

## 46. UserKNN 후보 모델

- 코드: `scripts/zobbo0408_userknn.py`.
- 기존 ItemKNN이 상품 간 유사도를 이용했다면, UserKNN은 구매 이력이 비슷한 사용자를 찾아 그들이 소비한 상품을 추천한다.
- 희소 상품을 함께 소비한 관계를 더 중요하게 보는 IUF(inverse user frequency) 가중치를 선택적으로 적용한다.
- 메모리 절약을 위해 전체 사용자 유사도 행렬을 만들지 않고, cosine 최근접 이웃만 직접 탐색한다.
- 탐색 범위: IUF power 0/0.5/1.0, 이웃 수 25/50/100/200/400, 인기 가중치 0/0.1/0.2/0.4.
- 같은 IUF 설정에서는 최대 400개 이웃을 한 번만 구한 뒤 작은 이웃 수 실험에 재사용한다.
- random validation과 submission 생성을 지원하며, 본 실험은 아직 실행하지 않았다.
- 목적은 기존 0.07057 재랭커와 다른 사용자 기반 협업 신호를 확보하는 것이다.

### 1차 탐색 결과와 이웃 수 확장

- 최고: IUF power 0.50, neighbors 400, popularity weight 0.00, Recall@20 **0.04299**.
- popularity를 섞지 않는 결과가 최고였으므로 UserKNN 고유 신호만 유지한다.
- 최고 이웃 수가 기존 탐색 상한 400에 걸렸기 때문에 상한 도달 여부를 판단할 수 없다.
- `--tune-neighbors`를 추가해 IUF power 0.50과 popularity weight 0을 고정하고 neighbors 400/600/800/1200/1600을 비교한다.
- 전체 사용자 수가 많더라도 이웃 수를 지나치게 늘리면 관련 없는 사용자 혼입과 메모리 사용량이 커지므로 우선 1600까지만 단계적으로 확인한다.

### 이웃 수 확장 결과

- neighbors 400/600/800/1200/1600의 Recall@20은 각각 0.04299/0.04411/**0.04464**/0.04394/0.04389였다.
- 최고 조건: IUF power 0.50, neighbors 800, popularity weight 0.00, Recall@20 **0.04464**.
- 800 이후 성능이 하락하므로 이웃 수를 무작정 늘리는 것은 효과가 없고, 관련성이 낮은 사용자가 섞이면서 잡음이 증가한 것으로 해석한다.
- 다음 후보 실험은 neighbors 650~1000과 IUF power 0.3~0.7의 국소 탐색이다.

### UserKNN 세부 탐색 코드

- `--tune-fine` 모드를 추가했다.
- neighbors: 650/700/750/800/850/900/1000.
- IUF power: 0.3/0.4/0.5/0.6/0.7.
- 1차 탐색에서 popularity weight 0이 최고였으므로 0으로 고정한다.
- 각 IUF power마다 최대 1000개 이웃을 한 번 계산하고 모든 이웃 수 설정에서 재사용한다.
- Codex는 코드만 수정했으며 실행 및 문법 검사는 사용자가 수행한다.

### UserKNN 세부 탐색 결과 및 재랭커 결합

- 최고 조건: IUF power 0.40, neighbors 750, popularity weight 0.00, Recall@20 **0.04479**.
- 인접 조건의 차이가 작아 단독 모델의 추가 미세조정보다 앙상블 보완 효과를 확인하기로 했다.
- `scripts/zobbo0408_enhanced_reranker.py`의 보조 특징에 UserKNN 점수를 추가했다.
- 기존 SASRec/Review-TFIDF/Metadata Tower에 UserKNN이 추가되어 보조 모델이 3개에서 4개가 됐다.
- 재랭커 입력은 원시 점수 9개, base-base 상호작용 10개, base-aux 상호작용 20개, 사용자 문맥 5개로 총 44차원이다.
- UserKNN은 후보 생성에는 사용하지 않고 기존 강한 후보의 순서만 보완하므로 후보 품질을 직접 낮추지 않는다.
- 기본 UserKNN 설정은 neighbors 750, IUF power 0.40, popularity weight 0이다.
- Codex는 코드를 수정했지만 실행 및 문법 검사는 하지 않았다.

### UserKNN 재랭커 결합 결과

- candidate Recall@200: 0.32182로 기존 feature-mode 후보 집합과 동일하다.
- baseline same-users Recall@20: 0.06761.
- Enhanced Reranker Recall@20: **0.07115**.
- 기존 EASE feature 재랭커 0.07057보다 +0.00058 상승해 UserKNN이 순위 보완 신호로 유효했다.
- 20 epoch의 loss가 0.57051에서 0.49988까지 대체로 계속 감소했으므로 30 epoch를 추가 확인한다.
- 다만 training loss 감소가 Recall 상승을 보장하지 않으므로 30 epoch 결과가 악화되면 20 epoch를 유지하고, 개선될 때만 40 epoch를 비교한다.
- 로그: `35_userknn_enhanced_reranker.log`.

### 30 epoch 확장 결과

- training loss는 epoch 20의 약 0.49990에서 epoch 30의 0.49669로 감소했다.
- 그러나 Recall@20은 20 epoch의 **0.07115**에서 30 epoch의 **0.07060**으로 하락했다.
- loss는 학습 쌍의 순위 구분 능력이고 Recall@20은 실제 Top-20 품질이므로 두 값이 항상 함께 좋아지지는 않는다.
- epoch 20 이후 gate 사용자에 과적합된 것으로 판단하며 최종 기본값은 20 epoch를 유지한다.
- 로그: `36_userknn_reranker_e30.log`.

### UserKNN 후보 생성 추가

- 기존 UserKNN은 재랭커 특징으로만 사용되어 candidate Recall@200이 0.32182로 변하지 않았다.
- `scripts/zobbo0408_enhanced_reranker.py`에 `--userknn-mode feature|candidate`를 추가했다.
- `candidate` 모드는 UserKNN의 상위 200개 상품을 기존 Ordering Hybrid/LightGCN/Content-TFIDF/ALS 후보 합집합에 추가한다.
- 이미 소비한 상품은 UserKNN 후보에서도 제외한다.
- UserKNN 점수는 후보 생성과 동시에 기존 44차원 재랭커 특징에도 계속 사용한다.
- EASE는 이전 최고 설정대로 feature-only를 유지하며 epoch는 과적합 전의 20을 사용한다.
- 평가 기준은 candidate recall 상승 여부와 최종 Recall@20이 기존 최고 0.07115를 넘는지다.
- Codex는 코드만 수정했으며 실행 및 문법 검사는 하지 않았다.

### UserKNN 후보 생성 결과

- gate-train candidate recall: 0.31870 → 0.32958.
- 독립 평가 사용자 candidate Recall: 0.32182 → **0.33122**.
- 최종 Recall@20: 0.07115 → **0.07129**.
- UserKNN 후보가 정답 포함률은 약 +0.00940 높였지만 최종 Recall 상승은 +0.00014에 그쳤다.
- 따라서 후보 다양성은 유효하지만 늘어난 후보를 재랭커가 충분히 상위 20개로 올리지 못하는 것이 다음 병목이다.
- 다음 우선순위는 candidate-k 100/150/250/300 비교 후, Content-TFIDF v2 후보 추가와 LambdaMART 재랭커 실험이다.
- 로그: `37_userknn_candidate_reranker.log`.

### Candidate-K 자동 탐색 코드

- `scripts/zobbo0408_enhanced_reranker.py`에 `--tune-candidate-k`를 추가했다.
- 비교값은 후보 생성 모델당 100/150/200/250/300개다.
- LightGCN/ALS/TF-IDF 등 공통 모델은 한 번만 준비하고, 각 Candidate-K마다 학습 쌍 생성과 재랭커 학습·평가만 다시 수행한다.
- 모든 설정은 동일한 gate/evaluation 사용자 분할, random seed, 20 epoch를 사용한다.
- 각 설정의 candidate recall과 최종 Recall@20을 출력하고, 마지막에 전체 요약과 최고 Candidate-K를 출력한다.
- 최고 설정의 재랭커 가중치만 validation checkpoint에 저장한다.
- EASE는 feature-only, UserKNN은 candidate+feature 설정을 유지한다.
- Codex는 코드만 수정했으며 실행 및 문법 검사는 하지 않았다.

### Candidate-K 탐색 결과

- Candidate-K 100/150/200/250/300의 candidate recall은 각각 0.24301/0.29284/0.33122/0.36273/0.39110이었다.
- 최종 Recall@20은 각각 0.07101/0.07043/0.07118/0.07030/0.07122였다.
- 이번 동일 실행 내 최고는 K=300의 0.07122지만, 이전 K=200 단독 실행 최고 0.07129보다 낮아 유의미한 개선으로 보기 어렵다.
- 후보 수를 200에서 300으로 늘리며 정답 포함률은 +0.05988 상승했지만 최종 Recall은 사실상 정체했다.
- 현재 병목은 후보 생성이 아니라 후보 중 정답을 Top-20으로 올리는 재랭킹 성능이다.
- 모델 초기화와 일부 연산의 미세한 비결정성 때문에 0.0001 수준 차이는 잡음으로 취급한다.
- 안정성과 계산량을 고려해 기본 Candidate-K는 200을 유지하고, 다음 단계는 LambdaMART 계열 학습형 랭커를 검토한다.
- 로그: `38_candidate_k_tune.log`.

## 47. LambdaMART 재랭커

- 코드: `scripts/zobbo0408_lambdamart_reranker.py`.
- 기존 신경망 재랭커와 동일한 후보 생성 모델과 44차원 특징을 사용한다.
- 후보는 Ordering Hybrid/LightGCN/Content-TFIDF/ALS/UserKNN 합집합이며 EASE/SASRec/Review-TFIDF/Metadata Tower/UserKNN 점수를 순위 특징으로 사용한다.
- 사용자 한 명의 후보 묶음을 하나의 query group으로 구성하고 정답 상품 label 1, 나머지 sampled negative label 0으로 LambdaRank를 학습한다.
- gate 사용자 18,021명 중 80%는 ranker 학습, 20%는 early stopping에 사용하고, 외부 평가 사용자 18,022명은 최종 Recall 측정에만 사용한다.
- 기본값: Candidate-K 200, 사용자당 positive당 random negative 30개, 최대 1000 trees, learning rate 0.03, leaves 31, early stopping 50.
- 현재 최고 신경망 재랭커와 공정하게 비교하기 위해 EASE feature-only, UserKNN candidate+feature, IUF 0.40, neighbors 750을 유지한다.
- 목표는 후보 Recall 증가가 최종 Top-20으로 연결되지 않는 현재 재랭킹 병목을 개선하는 것이다.
- `lightgbm` 패키지가 필요하다.
- Codex는 코드만 작성했으며 설치, 실행 및 문법 검사는 하지 않았다.

### LambdaMART 결과

- LightGBM 4.7.0 설치 및 실행 성공.
- rank-train: 236,282 rows, 6,336 groups, candidate recall 0.32696.
- rank-validation: 63,147 rows, 1,678 groups, candidate recall 0.33978.
- validation NDCG@20 최고 0.437034, best iteration 132에서 early stopping.
- 외부 평가 candidate Recall@200: 0.33122.
- 최종 LambdaMART Recall@20: **0.06822**.
- 기존 신경망 Enhanced Reranker 최고 0.07129보다 -0.00307 낮아 주력 모델로 채택하지 않는다.
- 원인은 NDCG 최적화와 전체 Recall@20의 목표 차이, sampled negative 기반 query 구성, 정답 후보가 포함된 사용자만 rank 학습에 남는 선택 편향 가능성이다.
- LightGBM의 `eval_set` deprecation warning은 학습 실패가 아니며 이번 성능 저하의 원인은 아니다.
- LambdaMART 모델은 실패 실험으로 보존하고 다음 단계는 Content-TFIDF v2를 통한 새로운 후보/특징 확보로 진행한다.
- 로그: `39_lambdamart_reranker.log`.

## 48. Content-TFIDF v2

- 코드: `scripts/zobbo0408_content_tfidf_v2.py`.
- 기존 v1은 제목/카테고리/브랜드/features를 하나의 문서로 합쳤지만, v2는 정보 필드를 별도 TF-IDF 공간으로 학습한다.
- title word 1~2gram 30k, title character 3~5gram 30k, category word 1~2gram 20k, store character 3~5gram 10k, features+description+details word 1~2gram 40k를 사용한다.
- 문자 n-gram은 철자 변형, 상품 코드, 브랜드 표기 차이를 보완한다.
- 필드별 행렬을 각각 정규화한 뒤 가중 결합하고 다시 L2 정규화한다.
- preset 네 종류: balanced, structured, title, body.
- `--tune`은 네 preset을 동일 random validation에서 비교하고 최고 결과를 출력한다.
- 단독 Content-TFIDF v1의 Recall@20 0.02981을 먼저 넘는지 확인한 후, 개선될 때만 후보 생성 및 재랭커 특징으로 결합한다.
- 예상 시간은 약 3~10분이며 주로 CPU와 메모리를 사용한다. TF-IDF 희소행렬은 총 최대 약 130k 열이다.
- Codex는 코드만 작성했으며 실행 및 문법 검사는 하지 않았다.

### Content-TFIDF v2 결과

- balanced: 0.02431.
- structured: 0.02016.
- title: **0.02778**.
- body: 0.02572.
- 최고는 title preset이지만 기존 Content-TFIDF v1 0.02981보다 -0.00203 낮다.
- 제목 중심 정보가 상세 설명이나 구조화 필드보다 강했지만, 필드별 벡터 공간을 분리하면서 단어 간 교차 연관성이 사라지고 희소도가 증가해 전체 성능은 하락했다.
- v2는 현재 최고 앙상블에 추가하지 않고 실패/비교 실험으로 보존한다.
- 다음 핵심 단계는 Ordering Artifact v2다.
- 로그: `40_content_tfidf_v2_tune.log`.

## 49. 현재 최고 앙상블 분석과 중장기 개선 계획

### 현재 최고 모델의 구조

- 후보 생성: Ordering Hybrid, LightGCN, Content-TFIDF, ALS, UserKNN.
- 특징 전용: EASE, SASRec, Review-TFIDF, Metadata Tower와 위 후보 모델 점수.
- 44차원 신경망 재랭커가 최종 Top-20을 결정한다.
- 현재 최고 random local Recall@20은 UserKNN candidate+feature, Candidate-K 200, epoch 20의 **0.07129**다.
- Candidate-K 300에서 candidate recall은 0.39110까지 상승했지만 최종 Recall은 0.07122에 머물러 재랭킹이 병목이다.

### 현재 충분히 활용하지 못하는 정보

- Ordering Artifact는 리뷰 파일의 사용자 첫 등장 순서만 사용한다. 실제 interaction 행 위치, 사용자 블록 시작/끝, 블록 길이, 경계 간 거리 정보는 버리고 있다.
- rating은 사용자 평균/표준편차 문맥에만 들어가며 각 interaction의 신뢰도나 긍정 강도로 사용하지 않는다.
- timestamp는 사용자 문맥과 실패한 단순 시간 감쇠에만 사용하며, 상품 전환 패턴이나 시기별 유행을 모델링하지 않는다.
- 리뷰 텍스트와 상세 metadata는 주로 재랭커 보조 점수이며 강한 후보 생성기로 사용되지 않는다.
- 생성해 둔 image embedding은 현재 최고 Enhanced Reranker에 포함되지 않는다.
- 모든 사용자에게 동일한 모델 결합을 적용해 짧은 이력/긴 이력, 희소/활성 사용자의 차이를 충분히 반영하지 않는다.
- 현재 random negative pairwise 학습은 실제 Top-20 경계의 어려운 후보를 정교하게 구분하지 못한다.

### 큰 폭 상승을 노리는 우선순위

1. **Ordering Artifact v2**: 리뷰 파일의 interaction 위치와 사용자 블록 경계를 그대로 이용해 위치 인접 사용자/아이템 후보를 생성한다. 현재 첫 등장 순서 기반 모델보다 정보 손실이 적으며 이번 데이터에서 가장 큰 상승 가능성이 있다.
2. **사용자 세그먼트별 Mixture-of-Experts**: 사용자 interaction 수, 평점 성향, 활동 기간, artifact 위치에 따라 모델 가중치와 재랭커를 다르게 적용한다. 단일 전역 결합의 한계를 줄인다.
3. **정확한 Recall@20 기반 가중치 탐색**: 후보 모델 점수와 rank를 정규화한 뒤 사용자 세그먼트별 가중치를 coordinate/Optuna 탐색으로 직접 Recall@20에 맞춘다. 신경망 loss와 실제 지표 불일치를 줄인다.
4. **Content v2 후보 결합**: 필드 분리 word/character TF-IDF가 v1보다 개선될 때만 후보 생성과 재랭커 특징에 추가한다.
5. **이미지·리뷰·상세 메타데이터 후보 생성**: 현재 보조 특징에 머문 정보를 독립 후보원으로 만들고, 각 신호의 candidate recall 증가량과 중복률을 측정해 선택한다.
6. **rating/time 다중 채널 CF**: high-rating/verified interaction과 일반 interaction을 분리한 ItemKNN/LightGCN 채널, 시기별 인기와 전환 패턴을 별도 특징으로 만든다.

### 권장 진행 순서

- 현재 진행 중인 Content-TFIDF v2 단독 검증을 완료한다.
- 다음 핵심 실험은 Ordering Artifact v2 단독 모델과 기존 후보 합집합 결합이다.
- 이후 사용자 세그먼트별 모델 성능표를 만들고 segment-aware weighted blend를 적용한다.
- 마지막으로 유효한 content/image/review 후보만 추가하고 재랭커를 재학습한다.
- 가장 큰 기대 개선은 Ordering Artifact v2와 segment-aware blending이며, 약한 모델을 단순히 더 추가하는 방식은 피한다.

## 50. 권영훈 V7과 zobbo0408 최고 모델의 확정 비교

### 확인한 저장소 상태

- 원격: `KwonYeongHun/DataMining_TeamProject.git`.
- 권영훈 최신 브랜치: `origin/kwonyeonghun`, commit `c9beb2e`.
- 권영훈 최고 V7: local Recall@20 **0.07836**, Kaggle **0.08170**.
- zobbo0408 최고: local Recall@20 **0.07129**.
- 두 local 점수는 같은 random 10% 계열이지만 권영훈은 fold 42 B 사용자 고정 평가와 훨씬 큰 전체 후보 학습을 사용하므로 절대값 비교와 구조 비교를 함께 본다.

### 구조 차이

- 후보: zobbo0408은 주요 5개 생성기, 권영훈 V7은 RP3beta/EASE/BPR/GF-CF/iALS/UserKNN/같은 날/LSA/문장 임베딩/순서/Mult-VAE 등 17개 출처와 사용자당 약 647개 후보를 사용한다.
- 특징: zobbo0408은 44개, V7은 모델별 원점수·사용자 내 순위·최대값 정규화·출처·카테고리/브랜드·날짜 근접·순서 이웃 등을 포함한 98개다.
- 학습량: zobbo0408 신경망은 random negative 약 19만 pair를 학습한다. V7 MLP는 후보 전체 기반 약 2,600만 행을 학습한다.
- 랭커: zobbo0408은 단일 MLP 1개, V7은 XGBoost·CatBoost·MLP를 여러 seed로 학습해 0.7/0.3 및 0.8/0.2로 혼합한다.
- 분포 보정: V7은 학습 시 이력 90%와 제출 시 이력 100%의 feature scale 차이를 quantile mapping과 여러 90% 서브샘플 예측 평균으로 보정한다. 이 단계만으로 Kaggle에서 약 +2.0%와 +0.44%가 확인됐다.
- 안정화: V7은 fold 3개, 여러 seed, 최대 16개 서브샘플 예측을 평균한다. zobbo0408은 사실상 한 분할·한 seed 의존도가 크다.

### Ordering Artifact 판단 정정

- 권영훈 V1에서 `ord_w30`은 feature importance 1위로 강한 신호였다.
- 그러나 양옆 이웃 공통 아이템, 아이템별 위치 구간 등 추가 Artifact 가설은 기존 순서 이웃 특징을 넘지 못했다.
- 따라서 Ordering Artifact v2가 다음 큰 상승원이라는 이전 예상은 철회한다. 기존 artifact를 유지하되 추가 확장은 사전 진단 없이 진행하지 않는다.

### 설명 가능한 핵심 개선점

- 약한 모델을 추가하는 것보다 모든 후보를 정답/비정답으로 학습하고 모델별 순위·출처를 제공하는 것이 우선이다.
- 서로 구조가 다른 랭커의 오류를 평균하는 방식은 V6/V7에서 두 번 연속 Kaggle 개선으로 이어졌다.
- 학습/제출 이력량 차이 보정은 가장 큰 실제 리더보드 상승 요소이며 최종 제출 파이프라인에 필수다.
- 이미지와 tail text 후보는 권영훈 실험에서도 이득이 없어 우선순위를 낮춘다.

## 51. XGBoost 전체 후보 랭커

- 코드: `scripts/zobbo0408_xgb_fullranker.py`.
- 기존 44개 특징에 9개 모델의 사용자 내 정규화 순위와 5개 후보 출처 표시를 추가해 총 58개 특징을 사용한다.
- random negative pair만 학습하지 않고 정답 후보가 하나 이상 있는 각 사용자의 후보 전체를 binary relevance로 학습한다.
- XGBoost 설정은 권영훈의 검증된 설명 가능한 구성과 맞춘다: binary logistic, lossguide, leaves 31, lr 0.03, subsample 0.8, column 0.9, L2 10.
- seed 42/43 모델을 각각 학습하고 확률을 평균한다.
- gate 사용자 중 80%는 학습, 20%는 early stopping, 별도 18,022명은 최종 Recall 평가에만 사용한다.
- 기존 후보·특징의 효과와 학습 방식의 효과를 분리하기 위한 실험이며 비교 기준은 0.07129다.
- 예상 시간은 RTX 3060 기준 약 15~35분, 주로 GPU 학습과 CPU/RAM 특징 생성이며 최대 메모리는 대략 10~20GB로 예상한다.
- Codex는 코드만 작성했으며 실행 및 문법 검사는 하지 않았다.

### 다중 fold·seed 확장

- 권영훈의 `16`은 학습 fold 수가 아니라 제출 시 90% 이력으로 만든 prediction subsample 수다.
- 권영훈 V7의 핵심 학습은 fold 3개와 랭커별 여러 seed이며, 이후 최대 16개 subsample 예측을 평균한다.
- zobbo0408 XGB FullRanker는 사용자 단위 K-fold와 다중 seed를 지원하도록 수정했다.
- 권장 대규모 1차 설정은 5-fold × seed 42/43/44/45/46 = 총 25개 XGBoost다.
- 각 fold는 gate 사용자 80%로 학습하고 20%로 early stopping하며, 외부 평가 사용자 18,022명은 어떤 모델 학습에도 사용하지 않는다.
- 후보 전체를 학습하되 정답 후보가 하나도 없는 사용자는 상대 순위를 배울 수 없어 제외한다.
- 16-fold 학습은 fold당 validation이 너무 작고 80개 모델이 필요해 비용 대비 이득이 낮으므로 사용하지 않는다.
- 5-fold 결과가 유효하면 다음 단계로 권영훈 방식의 8~16개 90% history subsample prediction average를 별도 추가한다.
- 예상 시간은 RTX 3060 기준 약 1~3시간, GPU 중심이며 feature 생성은 CPU/RAM을 사용한다.

## 52. 국제학회 논문 기반 후속 모델 조사

### 조사 원칙

- ACM CIKM/WSDM/SIGIR, ICLR 등 논문 원문과 공식 논문 페이지를 우선 확인했다.
- 현재 팀 모델과 정보가 겹치는지, 외부 데이터 없이 구현 가능한지, 후보 다양성을 늘릴 수 있는지를 기준으로 골랐다.
- 단독 Recall뿐 아니라 현재 후보 합집합 밖의 정답을 얼마나 새로 잡는지와 기존 모델 top-20 중복률을 함께 평가한다.

### 1순위: SimpleX

- 논문: Mao et al., `SimpleX: A Simple and Strong Baseline for Collaborative Filtering`, CIKM 2021.
- 핵심은 복잡한 GNN보다 cosine contrastive loss와 큰 negative sampling ratio다.
- 논문 Amazon-Books에서 Recall@20 0.0583으로 LightGCN 0.0411보다 높게 보고됐다.
- 우리 BPR/LightGCN과 학습 목적이 달라 새로운 후보를 만들 가능성이 있고, 원리가 단순해 보고서 설명도 쉽다.
- 현재 XGB FullRanker 종료 후 가장 먼저 단독 및 incremental candidate recall을 검증한다.

### 2순위: RecVAE

- 논문: Shenbin et al., `RecVAE: a New Variational Autoencoder for Top-N Recommendations with Implicit Feedback`, WSDM 2020.
- 기존 Mult-VAE보다 composite prior와 분리된 encoder/decoder 학습으로 과적합을 줄이는 방식이다.
- 권영훈 V7은 Mult-VAE를 사용하지만 RecVAE는 사용하지 않았다.
- 다만 Mult-VAE의 로컬 개선이 Kaggle에 전달되지 않았으므로 SimpleX보다 우선순위가 낮다.

### 3순위: DiffRec

- 논문: Wang et al., `Diffusion Recommender Model`, SIGIR 2023.
- 사용자의 interaction 벡터에 노이즈를 넣고 복원하며 미래 interaction 확률을 학습한다.
- 기존 MF/GNN/ItemKNN과 구조가 크게 달라 후보 다양성은 기대되지만 학습·튜닝 비용이 크다.
- SimpleX/RecVAE 이후에도 후보 다양성이 부족할 때 실험한다.

### 보류: UltraGCN, LightGCL/SimGCL, SVD-GCN

- UltraGCN(CIKM 2021)은 무한 GCN 효과를 constraint loss로 근사해 LightGCN보다 빠르고 강한 모델이다.
- LightGCL(ICLR 2023), SimGCL(SIGIR 2022)은 SVD 또는 embedding noise 기반 contrastive graph learning이다.
- SVD-GCN(CIKM 2022)은 truncated SVD와 spectral reweighting으로 LightGCN을 단순화한다.
- 그러나 현재 권영훈 GF-CF, EASE, iALS 및 우리 LightGCN/LowRank-EASE와 신호 중복이 커 신규 정답 기여를 먼저 입증하지 않으면 구현하지 않는다.

### 논문이 지지하는 전체 방향

- RecSys Challenge 2022 패션 추천 논문들도 여러 모델로 후보를 만들고 GBDT로 순위를 정하는 2단계 구조를 사용했다.
- 따라서 현재 `다양한 후보 생성 → 전체 후보 XGBoost/CatBoost/MLP → 여러 split/seed 평균` 방향은 타당하다.
- 후속 모델은 단독 점수만 보고 추가하지 않고, V7 또는 XGB FullRanker 후보 밖 정답의 증가량이 있을 때만 앙상블에 포함한다.

## 53. 전체 팀원 브랜치 분석

### 브랜치별 역할

- `origin/sean237333`: ItemKNN/전체 인기/시점 인기 모델로 random split과 temporal split을 진단했다. 실질 내용은 `main`에 병합됐으며 random validation 유지의 근거다.
- `origin/gnoesj`: EASE/RP3beta/BPR, 2단계 LightGBM, Ordering Artifact, 후보 다양화, 분위 매핑과 test-time subsampling을 단계적으로 검증했다.
- `origin/kwonyeonghun`: gnoesj 파이프라인을 이어 GF-CF/UserKNN/iALS/Mult-VAE 후보와 98개 특징, XGBoost/CatBoost/MLP 혼합, 최대 16개 subsample 예측으로 확장했다.
- `origin/zobbo0408`: LightGCN/SASRec/LowRank-EASE/SLIM/BM25/리뷰/메타데이터/이미지/여러 재랭커를 폭넓게 실험했으며 현재 XGB FullRanker를 실행 중이다.

### 팀에서 이미 확실히 검증한 사실

- random split이 temporal보다 leaderboard 생성 방식에 가깝다.
- RP3beta, EASE, Ordering Artifact는 강한 기본 신호다.
- BPR/LSA/문장 임베딩처럼 기존 co-occurrence와 다른 후보가 candidate recall과 최종 점수를 크게 올렸다.
- Ordering Artifact 추가로 gnoesj v3→v4 Kaggle 점수가 0.06546→0.07625로 크게 상승했다.
- train 90%로 학습한 feature와 test 100% feature의 scale 불일치를 quantile mapping으로 보정해 0.07725→0.07831로 상승했다.
- 90% history subsample prediction과 quantile prediction 평균으로 0.07831→0.07876으로 상승했다.
- XGBoost+CatBoost+MLP처럼 오류가 다른 랭커 혼합은 V6/V7에서 연속으로 Kaggle 상승을 만들었다.

### 팀에서 이미 효과 없거나 낮다고 검증한 것

- fold 3→5: local +0.00020, Kaggle −0.00008로 효과 없음. fold 수 추가 확대는 중단한다.
- 리뷰 텍스트 임베딩 12개 특징: +0.00020, 신뢰구간이 0을 포함해 미채택.
- 이미지 CLIP/FashionCLIP과 tail text 후보: 최종 성능 개선 없음.
- Mult-VAE 후보/특징: local은 상승했지만 Kaggle 효과는 거의 0.
- 추가 Ordering Artifact 가설, item transition, 최근 메타 일치, LightGBM rank objective 혼합은 효과가 작거나 불확실했다.
- subsample 8→16은 Kaggle 0.08118→0.08116으로 차이가 없어 8개 부근에서 이미 포화됐다.

### zobbo0408 기법과의 상호작용 판단

- UserKNN, ALS, EASE, Mult-VAE, 텍스트, ordering은 이미 권영훈 V7에 포함되어 추가 시너지가 작다.
- LightGCN은 GF-CF와 중복 가능성이 높고 우리 단독 점수도 약해 우선순위가 낮다.
- SASRec/시간 감쇠는 random split에서 약해 V7 결합 우선순위가 낮다.
- 리뷰·메타데이터·이미지는 우리와 다른 팀원 실험 모두에서 약해 반복하지 않는다.
- 우리 XGB FullRanker의 전체 후보 학습·순위·출처 특징은 권영훈 방식의 축소 재현으로, 현재 실행 결과를 통해 학습 방식 효과만 분리 확인한다.

### 공동 후속 실험 우선순위

1. **SimpleX 신규 후보**: 어느 팀원도 사용하지 않았고 CCL과 큰 negative ratio로 기존 BPR/LightGCN과 다른 학습 신호를 만든다.
2. V7 후보 밖 정답 회수량을 top50/top100에서 먼저 측정한다. candidate recall 증가가 +0.005 미만이면 결합하지 않는다.
3. 유효하면 V7에 `s_simplex`, 사용자 내 `r_simplex`, `z_simplex`, 후보 출처 bit를 추가하고 XGBoost/CatBoost/MLP 혼합을 그대로 재학습한다.
4. 다음 후보는 RecVAE이며, 기존 Mult-VAE 밖 정답 회수량이 있을 때만 추가한다.
5. DiffRec은 구조적 다양성은 크지만 비용이 높아 SimpleX/RecVAE 이후로 둔다.

### 현재 실행 해석

- 진행 중인 5-fold×5-seed XGB FullRanker는 우리 파이프라인에서 다중 평균 효과를 확인하는 실험으로 완료한다.
- gnoesj의 fold 확대 결과상 fold 자체의 큰 상승은 기대하지 않는다.
- 결과 이후에는 16-fold 학습으로 확대하지 않고 V7 기반 SimpleX 후보 기여 실험으로 전환한다.

### XGB FullRanker 재설계 (팀 전체 분석 반영)

- 사용자가 5-fold 실행을 중단했고, gnoesj의 검증 결과에 따라 기본을 3-fold로 되돌렸다.
- seed도 권영훈 XGBoost 구성과 맞춰 42/43/44의 3개로 설정했다. 총 3×3=9개 모델을 평균한다.
- EASE는 feature-only에서 candidate+feature로 변경했다. gnoesj/kwonyeonghun 파이프라인에서 EASE top 후보가 핵심 후보원으로 검증됐기 때문이다.
- 후보 출처 표시는 Ordering/LightGCN/Content/ALS/EASE/UserKNN의 6개로 확장했다.
- 특징은 기존 44개 + 모델별 사용자 내 rank 9개 + 후보 출처 6개 = 총 59개다.
- 각 fold·seed 단독 Recall@20도 함께 출력해 단순 평균의 개선과 모델 다양성을 확인할 수 있게 했다.
- 모든 후보를 binary relevance로 학습하고 외부 평가 사용자 18,022명은 계속 완전히 분리한다.
- 이 실험은 권영훈 V7 전체를 복제하는 것이 아니라, 우리 후보·특징에서 검증된 `전체 후보 + rank/source + fold/seed 평균` 효과를 분리 측정한다.
- 예상 시간은 RTX 3060 기준 약 30~90분, GPU 학습과 CPU/RAM 특징 생성을 사용한다.

### XGB FullRanker의 팀 브랜치 참고 출처 명시

이 코드는 zobbo0408 단독 아이디어로 표기하지 않는다. 공유 저장소의 아래 브랜치를 직접 확인하고 검증 결과를 참고해 개발했다.

#### `origin/sean237333` 및 `origin/main` (`bf8edd7`)

- 최상윤의 `scripts/sean237333_probe_split.py`는 ItemKNN, 전체 인기, 시점 인기 모델을 random/temporal 분할에서 비교했다.
- random ItemKNN 0.03387, temporal ItemKNN 0.02403 등으로 leaderboard가 random holdout에 가까운지 판별하는 진단 기반을 만들었다.
- 이번 코드는 그 결과를 따라 `split=random`을 기본 평가 조건으로 유지한다.
- 최상윤 브랜치의 모델 코드를 XGB 랭커에 직접 복사한 것은 아니며, 검증 분할 선택 근거를 참고했다.

#### `origin/gnoesj` (`d8762ec`, 최재성)

- RP3beta, EASE, BPR-MF, iALS, LSA/문장 임베딩, 같은 날 동시구매, Ordering Artifact 후보와 2단계 LightGBM binary ranker를 단계적으로 검증했다.
- 후보 전체에 정답 여부를 붙여 binary GBDT로 학습하고, 모델 원점수·사용자 내 순위·최대값 정규화·후보 출처·메타 특징을 사용하는 구조를 만들었다.
- EASE/RP3/BPR/텍스트처럼 성격이 다른 후보 합집합이 큰 개선을 만들었다는 결과를 참고했다.
- fold 3→5가 local 0.07475→0.07496, Kaggle 0.07725→0.07717로 효과가 없다는 검증을 따라 이번 코드의 fold를 3으로 정했다.
- 학습 이력 90%와 test 이력 100%의 feature scale 차이를 quantile mapping과 test-time 90% subsampling으로 보정한 방법은 향후 제출 단계에 적용할 항목으로 남겼다.
- 이번 코드에 직접 반영한 부분: 전체 후보 binary 학습, 사용자 내 rank, 후보 출처, EASE 후보, 3-fold.

#### `origin/kwonyeonghun` (`c9beb2e`, 권영훈)

- gnoesj 기반을 GF-CF, UserKNN, iALS, Mult-VAE 등 17개 후보원과 98개 특징으로 확장했다.
- V6에서 XGBoost 0.7 + CatBoost 0.3, V7에서 그 혼합 0.8 + MLP 0.2를 사용했고 여러 seed와 subsample 예측을 평균했다.
- V7은 local 0.07836, Kaggle 0.08170으로 현재 확인된 팀 최고다.
- 서로 다른 모델 구조의 오류 평균과 다중 seed 안정화가 실제 Kaggle 개선으로 두 번 이어졌다는 결과를 참고했다.
- 이번 코드에 직접 반영한 부분: XGBoost lossguide/leaves31/lr0.03/L2 10 계열 설정, seed 42/43/44 평균, fold별 모델 평균.
- 이번 코드는 권영훈 V7 전체를 복제하지 않는다. CatBoost, V7 MLP, 98개 전체 특징, quantile mapping, 최대 16개 subsample 제출 보정은 아직 포함하지 않았다.

#### `origin/zobbo0408` 및 현재 로컬 미커밋 작업

- 원격 `origin/zobbo0408`에는 초기 공용 구조만 있으며, 실제 zobbo0408 실험 코드는 현재 데스크톱 작업 트리의 미커밋 파일들이다.
- Ordering Hybrid, LightGCN, Content-TFIDF, ALS, EASE, UserKNN, SASRec, Review-TFIDF, Metadata Tower와 Enhanced Reranker를 개발했다.
- 현재 XGB FullRanker는 이 모델들의 44차원 Enhanced Reranker 특징을 기반으로 한다.
- 이번 코드에 직접 반영한 부분: Ordering/LightGCN/Content/ALS/EASE/UserKNN 후보·점수, SASRec/Review/Metadata 보조 점수, 사용자 문맥과 모델 간 상호작용 특징.

#### 최종 표기 원칙

- 보고서에는 `팀원 브랜치 분석을 바탕으로 한 통합·확장 실험`으로 기술한다.
- 최재성의 전체 후보 GBDT·rank/source·3-fold 근거, 권영훈의 multi-seed/heterogeneous ranker 근거, 최상윤의 random split 진단, zobbo0408의 추가 모델 특징을 각각 구분해 인용한다.
- 각 팀원의 기여를 zobbo0408의 독자 개발로 오인시키지 않는다.

### 실행 환경 메모

- 장시간 실험은 `tmux attach -t feature5-final` 세션에서 진행한다.
- 첫 실행은 가상환경에 `xgboost`가 없어 시작 전에 종료됐다.
- `python -m pip install xgboost` 설치 후 동일 명령을 다시 실행해야 한다.

## 2026-11-18 논문 기반 후속 모델 적합성 재검토

논문 수치 자체는 전처리와 분할이 달라 우리 로컬 점수와 직접 비교하지 않는다. 우리 대회와의 적합성은 `암시적 피드백`, `기존 사용자 대상 전체 아이템 Top-20`, `Recall@20`, `Amazon 계열 검증`, `현재 V7 후보와의 비중복성`으로 판단한다.

### 우선순위

1. **SimpleX (최우선)**
   - 사용자 임베딩과 과거 아이템 임베딩을 단순 결합하고, cosine contrastive loss(CCL)와 많은 무작위 음수를 사용한다.
   - Amazon-Books Recall@20에서 LightGCN 0.0411 대비 SimpleX 0.0583이 보고되어 대회 구조와 직접적인 유사성이 높다.
   - 우리가 실패한 hard-negative 재랭킹과 다르게, 많은 random negative를 쓰는 표현 학습 모델이다.
   - 기존 EASE/GF-CF/KNN 후보와 다른 임베딩 후보를 만들 가능성이 있어 가장 먼저 후보 기여도를 측정한다.

2. **UltraGCN (두 번째)**
   - 반복적인 그래프 전파 없이 user-item 제약과 item-item 공출현 제약을 직접 최적화한다.
   - Amazon-Books와 Recall@20 조건이 잘 맞고 LightGCN보다 빠른 구조다.
   - 다만 item-item 정보가 GF-CF/EASE/RP3와 겹칠 수 있으므로 단독 점수보다 V7 밖 정답 회수량을 먼저 확인한다.

3. **L-DiffRec (세 번째, 비용 큼)**
   - 사용자 상호작용 벡터에 노이즈를 주고 복원하는 diffusion 추천이며, L-DiffRec은 아이템을 군집화해 잠재 공간에서 학습한다.
   - Amazon-book Recall@20에서 DiffRec 0.0822, L-DiffRec 0.0876이 보고되어 지표와 도메인이 잘 맞는다.
   - 기존 Mult-VAE와 다른 생성 방식이지만 구현·튜닝 비용이 크고, 우리 Mult-VAE가 앙상블에 기여하지 못했으므로 SimpleX/UltraGCN 다음에 검증한다.

4. **RecVAE (조건부)**
   - Mult-VAE를 composite prior, beta 설정, alternating training으로 개선한다.
   - 암시적 Top-N 문제에는 맞지만 논문 데이터가 MovieLens/Netflix/MSD이고 평가 분할도 우리 random 10%와 다르다.
   - 기존 Mult-VAE보다 새로운 정답을 회수하는지 확인될 때만 결합한다.

### 낮은 우선순위

- **LightGCL / SimGCL**: graph contrastive learning은 유효하지만 LightGCN/GF-CF 계열과 후보 중복 가능성이 크다.
- **SVD-GCN**: truncated SVD 기반으로 LowRank-EASE/GF-CF와 정보가 많이 겹친다.
- **T-DiffRec**: 시간 가중 확장이지만 우리 random validation과 기존 시간 감쇠 실험에서 효과가 약했다.

### 실제 채택 기준

- 논문의 높은 점수만으로 채택하지 않는다.
- 각 신규 모델의 standalone Recall@20과 함께 V7 후보 밖 정답 회수량, 후보 겹침률, 점수 상관을 측정한다.
- 우선 기준은 신규 모델 top-50/top-100 추가 시 candidate Recall이 최소 약 +0.005 증가하는지다.
- 통과하면 원점수, 사용자 내 rank, z-score, candidate-source flag를 V7/XGB 재랭커에 추가한다.
- 실행 순서는 현재 XGB FullRanker 완료 → SimpleX → UltraGCN → L-DiffRec → 필요 시 RecVAE다.

## 2026-11-18 XGB FullRanker 3-fold × 3-seed 결과

- 실행 로그: `outputs/feature5_logs/41_xgb_fullranker_f3s3.log`
- 구성: 3 folds × seeds 42/43/44 = XGBoost 9개 평균, 59개 특징, EASE/UserKNN candidate mode.
- 학습 후보 캐시: 5,602,273행, 양성 9,865개, candidate recall 0.33661.
- 최종 평가 candidate Recall@200: 0.33892.
- 개별 모델 Recall@20 범위: 0.06945~0.07139.
- 최종 평균 XGB-FullRanker Recall@20: **0.07169** (18,022명).
- 이전 Enhanced Reranker 최고 0.07129 대비 **+0.00040** 상승했다.
- 결론: fold/seed 평균은 소폭 안정화 효과가 있지만 큰 상승 요인은 아니다. 다음 실험은 후보 다양성을 추가하는 SimpleX를 우선한다.
- 저장 모델: `outputs/zobbo0408_xgb_fullranker_f{0,1,2}_s{42,43,44}.json` 총 9개.

## 2026-11-18 SimpleX 구현

- 새 파일: `scripts/zobbo0408_simplex.py`
- 논문: CIKM 2021 `SimpleX: A Simple and Strong Baseline for Collaborative Filtering`.
- 평균 이력 아이템 임베딩과 사용자 ID 임베딩을 `gamma`로 혼합한다.
- 사용자·아이템 간 cosine similarity를 사용하고 CCL(Cosine Contrastive Loss)로 학습한다.
- CCL은 양성 유사도를 1에 가깝게 만들고, margin보다 유사도가 높은 음수만 벌점으로 학습한다.
- 기본 설정은 Amazon-Books 논문 설정을 따라 dim=64, gamma=0.5, margin=0.4, negative_weight=300, random negatives=100이다.
- 각 사용자의 최근 100개 interaction을 평균 pooling하며, 기본적으로 이미 본 아이템은 음수 샘플에서 제외한다.
- random 10% validation, Recall@20, 이미 본 아이템 마스킹은 공용 코드와 동일하다.
- validation best epoch를 저장하며 `--no-submit`을 제거하면 전체 데이터 재학습과 제출 파일 생성까지 지원한다.
- 원격 저장 위치: `/home/chan/DataScience/DataMining_TeamProject/scripts/zobbo0408_simplex.py`.
- 문법 검사를 통과했으며 학습은 사용자가 직접 실행한다.
- 첫 실행 명령: `python -u scripts/zobbo0408_simplex.py --no-submit 2>&1 | tee outputs/feature5_logs/42_simplex_base.log`.
- RTX 3060 예상 시간: 약 20~60분. 다수 음수와 seen-negative 제거 때문에 실제 첫 epoch 시간으로 보정한다.
- 첫 결과 후 탐색 순서: negatives 100→200/500, margin 0.4 주변 0.2/0.6, gamma 0.5 주변 0.25/0.75. 한 번에 전 범위를 실행하지 않는다.

## 2026-11-18 앙상블 상호작용 점검

- 사용자는 당분간 tmux를 사용하지 않기로 했다. 이후 실행 명령은 일반 셸 기준으로 제공한다.
- 모델 수가 많다고 성능이 자동으로 상승하지 않는다. 후보 생성 기여와 재정렬 특징 기여를 분리해서 판단해야 한다.

### 기존 로그에서 확인된 긍정적 결합

- Ordering Hybrid 0.05270 → LightGCN 결합 0.05483: +0.00213.
- Ordering+LightGCN → Content-TFIDF 결합 0.06564: Content가 가장 큰 개선을 만들었다.
- 위 조합 → ALS 결합 0.06661: +0.00097.
- EASE는 candidate recall을 0.32182→0.33350으로 높였지만 최종 reranker 점수는 candidate/feature 모드 모두 0.07057로 같았다. 새 정답 후보를 찾지만 정렬기가 충분히 활용하지 못했다.
- UserKNN feature 추가: 0.07057→0.07115, candidate까지 추가: 0.07129.
- 3-fold×3-seed XGB FullRanker: 0.07169로 추가 +0.00040.

### 도움이 없거나 해로운 결합

- BM25는 최적 weight가 0.00이므로 제외.
- Mult-VAE도 최적 weight가 0.00이므로 제외.
- SLIM은 +0.00004로 검증 오차 수준이므로 제외 우선.
- hard negative ratio 0.25는 0.07057 부근에서 0.03692로 크게 하락했다.
- LambdaMART는 0.06822로 XGB/MLP 재랭커보다 낮았다.
- 재랭커 epoch 20→30은 0.07115→0.07060으로 과적합이 나타났다.
- Candidate-K를 200보다 크게 하면 candidate recall은 오르지만 최종 Recall@20은 오르지 않았다.

### XGB 특징 중요도 해석

- 9개 XGB 모델의 평균 gain에서 `Ordering×Content`가 가장 큰 특징이었다.
- 다음 주요 상호작용은 `Content×UserKNN`, `Content×Metadata`, `Content×ALS`였다.
- Ordering/LightGCN/ALS/EASE/UserKNN의 rank와 candidate-source 특징도 9개 모델 모두에서 사용됐다.
- 이는 모델 간 상호작용이 실제로 학습되고 있다는 증거지만, gain은 인과적 성능 향상을 보장하지 않는다. 상관된 특징도 높은 중요도를 가질 수 있다.

### 현재 결론과 필수 검증

- 현재 앙상블 전체는 긍정적이다. 특히 Ordering, Content, ALS, UserKNN과 XGB rank/source 결합은 점진적 상승이 재현됐다.
- 반면 SASRec, Review, Metadata의 raw/interaction 특징은 XGB가 사용하지만 독립적인 증분 효과는 아직 확인되지 않았다.
- candidate Recall@200은 0.33892인데 최종 Recall@20은 0.07169이므로 현재 핵심 병목은 후보 부족보다 최종 순위 학습이다.
- 다음 정식 검증은 leave-one-model-out ablation으로 한다: 같은 후보·fold·seed에서 모델 하나씩 제거하고 XGB를 다시 학습한다.
- 각 모델에 대해 (1) 제거 시 candidate recall 변화, (2) 제거 시 final Recall@20 변화, (3) 3개 seed 평균과 표준편차를 기록한다.
- 제거했을 때 final Recall@20이 같거나 상승하는 모델은 최종 특징에서 제외한다.

### SimpleX 첫 결과

- 별도 실행은 완료됐으며 best epoch=20, Recall@20=0.01834였다.
- 현재 설정에서는 단독 성능이 매우 낮아 바로 앙상블에 넣지 않는다. 우선 후보 중복/추가 정답 회수량을 측정하거나 CCL 설정을 재검토한다.
- validation 추이: epoch 1 0.01113 → 5 0.01282 → 10 0.01630 → 15 0.01812 → 20 0.01834 → 25 0.01769 → 30 0.01802 → 35 0.01773 → 40 0.01725.
- loss는 0.84924→0.59061로 계속 감소했지만 Recall은 epoch 20 이후 하락했으므로 과적합이다. epoch 확대는 하지 않는다.
- 실제 학습 시간은 첫 epoch 5.1초, 이후 epoch당 약 3.6~3.7초였다. 전체 40 epoch는 평가 포함 수분 이내였으므로 기존 20~60분 예상은 과도하게 보수적이었다.

## 2026-11-18 Leave-One-Model-Out 앙상블 검증 구현

- 새 파일: `scripts/zobbo0408_ensemble_ablation.py`.
- 목적: 모델을 많이 섞어서 생기는 긍정·부정 효과를 후보 생성과 최종 정렬 단계로 분리 검증한다.
- 대상 모델: Ordering, LightGCN, Content, ALS, EASE, SASRec, Review, Metadata, UserKNN 총 9개.

### 후보 생성 ablation

- Ordering/LightGCN/Content/ALS/EASE/UserKNN의 top-200 후보 합집합을 기준으로 한다.
- 각 후보 생성기를 하나씩 제거하고 Recall@200과 평균 후보 수 변화를 출력한다.
- 후보 생성기를 뺐을 때 Recall@200이 거의 변하지 않으면 해당 후보원은 중복도가 높다.

### 정렬 특징 ablation

- 모든 조건에서 전체 후보 합집합은 동일하게 고정한다.
- 모델 하나를 제거할 때 해당 모델의 raw score, 사용자 내 rank, candidate-source flag, 그 모델이 포함된 모든 교차 특징을 함께 제거한다.
- 제거된 특징으로 XGBoost를 처음부터 다시 학습해 Recall@20을 비교한다.
- 후보 차이가 섞이지 않으므로 모델의 순수한 재정렬 기여를 확인할 수 있다.
- 기본 설정은 3-fold×seed42 한 개다. full 기준 3개 + 9개 제거 조건 각 3개로 총 30개 XGBoost를 학습한다.
- 모든 조건의 예측은 한 번의 점수 생성 과정에서 함께 처리해 중복 계산을 줄였다.
- 결과는 `outputs/*_zobbo0408_ensemble_ablation.json`으로 저장한다.

### 실행 방침

- 당분간 tmux를 사용하지 않는다.
- 전체 실행 명령: `OPENBLAS_NUM_THREADS=1 python -u scripts/zobbo0408_ensemble_ablation.py 2>&1 | tee outputs/feature5_logs/43_ensemble_ablation_all.log`.
- 예상 시간: RTX 3060 기준 약 1.5~4시간, CPU/RAM 특징 생성과 GPU XGBoost 학습을 함께 사용한다.
- 빠른 1차 검사 명령: `OPENBLAS_NUM_THREADS=1 python -u scripts/zobbo0408_ensemble_ablation.py --models sasrec review metadata lightgcn 2>&1 | tee outputs/feature5_logs/43_ensemble_ablation_screen.log`.
- 빠른 검사는 full 포함 5조건×3-fold=15개 모델이므로 약 40~100분을 예상한다.
- 제거 후 점수가 개선되는 모델부터 제외 후보로 정하고, 차이가 작은 경우 seeds 42/43/44로 재확인한다.

## 2026-11-18 권영훈 V8 가져오기

- `git fetch origin`으로 `origin/kwonyeonghun` 최신 `ddd5477`을 확인했다.
- V8 코드 본체 커밋: `efbfc97` (`Add V8 (rankers retrained on 16 folds)`).
- V8 리더보드 기록 커밋: `f5b2ffe`, Kaggle Recall@20 **0.08252**로 V7 0.08170 대비 +0.00082.
- 현재 zobbo0408 작업 트리에는 브랜치 전체를 병합하지 않고 충돌 없는 버전 폴더만 복사했다.
- 가져온 폴더:
  - `scripts/V3_MultVAE_QmapSubsampleMix/`
  - `scripts/V5_SubsampleEnsemble16/`
  - `scripts/V6_XGB_CatBoost_RankerBlend/`
  - `scripts/V7_XGB_CatBoost_MLP_RankerBlend/`
  - `scripts/V8_MultiFold16_RankerBlend/`
- 이 파일들은 권영훈 브랜치의 코드이며 zobbo0408 독자 개발로 표기하지 않는다.
- V8 핵심: V7과 같은 98개 특징·후보·XGBoost/CatBoost/MLP 혼합을 사용하되 랭커 학습 fold를 3개에서 16개로 늘렸다.
- 학습 데이터는 약 2,860만 행이며 오답은 20% 표본 후 확률을 보정한다. Q와 미사용 분할 seed 16~23의 P를 0.5:0.5로 혼합한다.
- 로컬 성능은 V7 0.07836→V8 0.08078, 실제 LB는 0.08170→0.08252였다.
- 가상환경에 README 지정 버전 `catboost==1.2.10`을 설치했다.
- 즉시 사용 가능한 제출 파일을 원격 `submissions/1118_1852_kwonyeonghun_V8_f16_cat0.3_mlp0.2_w0.5_raw.csv`에 복사했다.
- 같은 CSV를 Windows `C:\Users\user\Documents\ChatGPT\데이터사이언스\1118_1852_kwonyeonghun_V8_f16_cat0.3_mlp0.2_w0.5_raw.csv`에도 복사했다.
- 검증 결과: 36,043명 전원 포함, 사용자당 20개, 중복 없음, item 범위 정상, train 기구매 상품 추천 0개.
- V8 전체 재현은 V3→V5→V6→V7의 캐시와 V8 단계가 필요하며 수 시간이 걸린다. 이미 검증된 CSV를 사용할 때는 재학습할 필요가 없다.
- 현재 파일들은 미커밋·미push 상태다.

## 2026-11-18 우리 XGB FullRanker와 권영훈 V8 차이 분석

- 현재 우리 최고 로컬 점수는 XGB FullRanker 약 0.07169이며, 권영훈 V8은 같은 계열 로컬 평가에서 0.08078, Kaggle LB 0.08252를 기록했다. 단, 두 로컬 평가는 평가 유저 선정 방식이 완전히 같지 않아 절대 점수를 그대로 동일 조건 비교로 보지는 않는다.
- 가장 큰 차이는 단순 모델 개수가 아니라 `후보 생성 → 특징 → 학습 데이터 → 분포 보정 → 최종 혼합` 전체 구조다.
- 후보: 우리는 주요 점수원의 top-200 합집합을 사용하고 Recall@200이 약 0.33892다. V8은 RP3b, EASE, BPR, LSA, 전이 점수, GF-CF, iALS, UserKNN, same-day, Ordering, Mult-VAE 등으로 유저당 평균 약 647개 후보를 만든다.
- 특징: 우리는 44개 기본 특징에 모델별 순위와 출처 표시를 더한 약 59개 특징이 중심이다. V8은 협업 점수, 유저 내 rank/정규화, 출처, 날짜 근접, 상품명 속성, 소재, 활동 기간, 가격/평점/카테고리 통계 등을 합쳐 약 98~101개 랭커 입력 특징을 쓴다.
- 학습량: 우리의 3-fold는 같은 gate 사용자 데이터를 나누어 학습한 모델 평균이며 독립적인 interaction 분할을 3번 추가한 구조가 아니다. V8은 실제 interaction 분할 seed 16개에서 정답 행을 모아 약 2,860만 행을 학습하므로 정답 학습량이 V7보다 약 5배 많다.
- 랭커 다양성: 우리는 XGBoost 여러 fold/seed가 중심이라 오류 형태가 비슷하다. V8은 XGBoost 3개, CatBoost 2개, MLP 5개의 예측을 섞어 트리 계열과 신경망의 서로 다른 오류를 보완한다.
- 불균형 처리: V8은 정답 행은 전부 유지하고 오답은 20%만 표본하며, 예측 후 표본 비율에 맞춰 확률을 수학적으로 보정한다. 우리는 전체 후보를 사용하지만 이와 같은 명시적 확률 보정은 없다.
- 학습/적용 분포 차이: V8은 90% 이력으로 학습한 특징과 100% 이력으로 예측할 때 생기는 크기 차이를 분위 매핑 Q로 보정한다. 우리는 이 분포 이동을 직접 보정하지 않는다.
- 예측 안정화: V8은 전체 이력 기반 Q와 학습에 쓰지 않은 8개 분할의 예측 평균 P를 0.5:0.5로 혼합한다. 이는 여러 데이터 관점의 test-time ensemble이며, 우리는 단일 후보/특징 구성의 예측 평균에 가깝다.
- V8 자체 실험에서 fold 3→16만으로 혼합 로컬 점수가 0.07836→0.08078 상승했다. 따라서 전체 격차 중 약 0.00242는 학습 fold 확대 효과로 직접 입증됐다. 나머지 차이는 V8 이전 단계에서 이미 구축된 후보·특징·Q/P 보정·이종 랭커의 누적 효과다.
- 다음 방향: 진행 중인 leave-one-model-out으로 우리 모델의 방해 요소를 제거한 뒤, V8을 그대로 복제하기보다 (1) 후보원별 Recall 기여, (2) 날짜·속성 특징, (3) 실제 interaction 다중 분할 학습, (4) Q/P 방식 분포 보정을 순서대로 이식해 단계별 상승을 기록한다.

## 2026-11-18 Leave-One-Model-Out 전체 결과

- full: ranking Recall@20 0.07163, candidate Recall@200 0.33892, 평균 후보 699.1개.
- Review 특징 제거 시 ranking 0.07176(+0.00014): 현재 구성에서는 방해하거나 불필요하므로 제거 대상으로 확정한다.
- LightGCN 특징 제거 시 ranking 0.07169(+0.00007): 재정렬 입력에서는 제거한다. 그러나 LightGCN 후보 제거 시 candidate Recall이 0.33892→0.31218(-0.02674)로 크게 하락하므로 후보 생성기로는 반드시 유지한다.
- Ordering 제거: ranking -0.00647, candidate -0.01230. 핵심 모델로 유지한다.
- Content 제거: ranking -0.00616, candidate -0.05555. 가장 중요한 후보·재정렬 정보 중 하나로 유지한다.
- ALS 제거: ranking -0.00174, candidate -0.02497. 유지한다.
- EASE 제거: ranking -0.00058, candidate -0.00770. 유지한다.
- SASRec 제거: ranking -0.00099. 단독 점수는 낮았지만 다른 모델과의 상호작용에서 유효하므로 유지한다.
- Metadata 제거: ranking -0.00041. 유지한다.
- UserKNN 제거: ranking -0.00031, candidate -0.00542. 유지한다.
- 최종 정리: Review는 완전 제거, LightGCN은 candidate-only로 변경한다. 나머지는 현재 증분 기여가 확인되어 유지한다.
- 작은 차이는 seed 잡음 가능성이 있으나, 장시간 추가 탐색을 줄이기 위해 위 구성을 다음 V8 기반 개발의 기본값으로 사용한다.
- 새로 확인된 사실: 우리 후보 풀은 평균 699.1개로 V8의 약 647개보다 작지 않다. 따라서 V8과의 주된 격차는 후보 개수보다 후보별 정교한 특징, 16개 interaction 분할 학습, 이종 랭커, Q/P 분포 보정에 있다.

## 2026-11-18 Ablation 반영 및 V8+ 코드

- 새 파일 `scripts/zobbo0408_clean_fullranker.py`를 추가했다.
- 기존 실험 파일을 변경하지 않고 wrapper 방식으로 ablation 정책을 적용한다.
- Review-TFIDF는 로딩·계산하지 않으며 raw/rank/interaction 특징에서도 완전히 제거한다.
- LightGCN은 후보 생성에는 그대로 사용하지만 raw/rank/source/interaction 재정렬 특징에서는 제거한다.
- 기존 59개 특징 중 두 모델에 연결된 중복 제외 17개 열을 제거해 42개 특징을 사용한다.
- Ordering, Content, ALS, EASE, SASRec, Metadata, UserKNN은 유지한다.

- 새 파일 `scripts/zobbo0408_v8_plus.py`를 추가했다.
- 권영훈 V8의 코드·예측 캐시를 기반으로 하며 V8 원 저작과 zobbo0408 확장 부분을 실행 로그에 명시한다.
- V8의 16 interaction folds, 약 2,860만 표본 행, 98/101개 특징, XGBoost/CatBoost/MLP, 음수 표본 확률 보정, Q/P 구조를 다시 구현하지 않고 검증된 결과를 직접 재사용한다.
- V8의 고정 혼합 비중 대신 XGBoost·CatBoost·MLP의 확률, 로짓, 모델 간 평균/분산/차이, 상호작용, 사용자 내 순위와 정규화 점수를 사용하는 작은 XGBoost stacker를 추가했다.
- V8 local B 사용자도 stacker 학습/평가 사용자로 절반 분리하여 고정 혼합, 튜닝 혼합, V8+ stacker를 별도로 출력한다.
- 음수는 기본 10% 표본하고 예측 확률을 다시 보정한다. seed 42/43/44 세 모델을 평균한다.
- final 모드는 V8 Q 캐시와 미사용 interaction split 16~23의 P 캐시를 stacker로 예측한 뒤 Q/P 0.5:0.5로 합쳐 제출 파일을 만든다.
- 두 파일 모두 원격 `zobbo0408` 작업 트리에 미커밋 상태로 추가했으며 `py_compile`과 `--help` import 검사를 통과했다. 학습이나 성능 평가는 실행하지 않았다.
- `zobbo0408_v8_plus.py --mode local`은 V6/V7/V8 local 예측 캐시가 먼저 필요하다. 캐시가 없다면 권영훈 V8 선행 파이프라인을 야간에 실행해야 한다.

### V8+ 구조에 대한 정확한 정정

- `zobbo0408_clean_fullranker.py`와 `zobbo0408_v8_plus.py`는 현재 하나로 연결된 통합 학습기가 아니라 서로 독립된 실험이다.
- clean_fullranker는 기존 우리 파이프라인에서 Review를 제거하고 LightGCN을 후보 전용으로 만든 모델이다. V8의 17개 후보원, 98~101개 특징, 16 interaction split, Q/P를 직접 포함하지 않는다.
- v8_plus는 권영훈 V8이 이미 생성한 `pred8.npz`, `kwonyeonghun_V8_Q_*.pkl`, `kwonyeonghun_V8_P*.pkl`을 입력으로 사용한다. 따라서 캐시를 만든 원래 V8 학습 과정에는 17개 후보원, 98~101개 특징, 16 folds, XGBoost/CatBoost/MLP, 20% 음수 표본 보정, Q/P가 포함되어 있지만 v8_plus가 이를 직접 다시 만들거나 clean_fullranker와 결합하지는 않는다.
- v8_plus의 새 stacker가 직접 보는 입력은 V8의 XGBoost/CatBoost/MLP 출력에서 만든 19개 결합 특징이다. local 모드는 `pred8.npz`만 사용하고, final 모드에서만 저장된 Q/P 캐시를 0.5:0.5로 결합한다.
- 따라서 사용자가 요청한 최종 목표인 `ablation-cleaned 우리 특징 + V8 전체 파이프라인` 단일 모델은 아직 완성되지 않았다. 다음 구현에서는 V8 feature/candidate builder를 기반으로 우리 ablation-positive 신호를 fold마다 누수 없이 추가해야 한다.

### V8 전체 자동 준비 구조 추가

- `zobbo0408_v8_plus.py`에 `--prepare-v8` 옵션을 추가했다.
- local 모드에서는 별도 프로세스로 V3 fold 42/1/2, V5 fold 3~15, V6 XGBoost+CatBoost, V7 MLP, V8 16-fold local을 순서대로 실행한다. 각 단계가 끝나야 다음 단계가 시작되어 메모리가 해제된다.
- final 모드에서는 위 과정에 V3 full-history test feature, 미사용 P fold 16~23, V8 final Q/P 파이프라인까지 추가한다.
- 따라서 `--prepare-v8` 실행 경로 하나 안에 V8의 17개 후보원, 98~101개 특징, 16 interaction folds, XGBoost 3/CatBoost 2/MLP 5, 음수 표본 확률 보정, Q 분위 매핑, P 8개 평균, Q/P 0.5 혼합이 모두 포함된다.
- 이들은 권영훈 V8 공식 구현을 호출하며 저작권/기여 출처를 유지한다. V8+의 zobbo0408 고유 추가분은 세 랭커 출력을 다시 결합하는 adaptive stacker다.
- `scripts/zobbo0408_run_clean_then_v8plus.sh`를 추가했다. clean_fullranker가 완전히 정상 종료된 후에만 v8_plus local 전체 준비와 평가가 시작된다. 두 결과는 서로 융합한 한 점수가 아니라 같은 한 번의 실행에서 출력되는 독립적인 두 모델 점수다.
- `set -euo pipefail`을 사용하므로 Python 또는 tee가 실패하면 다음 모델로 넘어가지 않는다.
- V8+ local 평가는 B 사용자를 stack-train/eval로 절반 분리한 `_eval` 체크포인트로 측정한다. 점수 출력 후 전체 B 사용자로 seed 42/43/44 stacker를 다시 학습해 `outputs/zobbo0408_v8_plus_stacker_s*.json` 제출용 체크포인트를 만든다.
- 제출용 실행은 `zobbo0408_v8_plus.py --mode final --prepare-v8`이다. V8 Q/P 캐시를 생성 또는 재사용하고 전체 사용자 재학습 stacker로 점수를 낸 뒤 `submissions/<시간>_zobbo0408_v8_plus.csv`를 저장·검증한다.

## 2026-11-19 연속 실행 첫 오류

- clean_fullranker는 정상 완료됐고 Recall@20=0.07159, candidate Recall@200=0.33892였다.
- 이후 V8+의 첫 단계 `V3 feature fold 42`에서 `ModuleNotFoundError: No module named 'sentence_transformers'`로 중단됐다.
- 원인은 V8 후보/특징 중 SentenceTransformer 임베딩 `BAAI/bge-small-en-v1.5`를 만들기 위한 선택 의존성 `sentence-transformers`가 가상환경에 설치되지 않은 것이다.
- xgboost 3.4.1, catboost 1.2.10, lightgbm 4.7.0, torch 2.14.1+cu126, implicit 0.7.3, scikit-learn 1.9.1 등 나머지 확인된 핵심 의존성은 설치되어 있다.
- `python -m pip install sentence-transformers`가 필요하며 transformers, huggingface-hub, tokenizers 등은 함께 설치된다. 첫 재실행 시 Hugging Face에서 `BAAI/bge-small-en-v1.5` 모델 가중치를 한 번 내려받고 `outputs/gnoesj_item_st_bge-small-en-v1.5.npy`로 임베딩을 캐시한다.
- clean 결과는 이미 확보됐으므로 전체 연속 스크립트를 다시 실행할 필요 없이 V8+ 명령부터 재개한다.

## 권영훈 V1→V8과 zobbo0408 V8+ 발전 과정

- V1 (LB 0.07864): 최재성의 2단계 랭커를 바탕으로 RP3beta, EASE, BPR, GF-CF, iALS, UserKNN, same-day, LSA, 문장 임베딩, Ordering 등 15개 후보원을 합쳐 약 598개 후보를 만들고 84개 특징을 LightGBM으로 재정렬했다.
- V2 (LB 0.08029): 날짜 근접, 상품명 속성, 소재 특징을 추가해 95개 특징으로 확장하고 XGBoost로 변경했다. 가장 큰 개선은 학습 90% 이력과 제출 100% 이력의 특징 분포 차이를 분위 매핑 Q로 보정한 것이다.
- V3 (LB 0.08060): Mult-VAE top50/100을 추가해 17개 후보원, 약 647개 후보, 98개 특징으로 확장했다. 전체 이력 기반 Q와 학습 조건과 같은 90% 이력 예측 P를 혼합했다.
- V4 (LB 0.08118): P 서브샘플을 3개에서 8개로 늘려 불안정한 추천을 평균했다. 모델과 특징은 V3와 같다.
- V5 (LB 0.08116): P 서브샘플을 16개까지 늘렸으나 V4보다 실질적 개선이 없어 8개 정도면 충분하다는 근거를 얻었다.
- V6 (LB 0.08146): XGBoost와 오류 형태가 다른 CatBoost를 0.7:0.3으로 혼합했다.
- V7 (LB 0.08170): XGBoost+CatBoost에 MLP를 0.2 비중으로 추가해 세 종류 랭커의 오류를 보완했다.
- V8 (LB 0.08252): 특징·후보는 V3/V7과 같게 유지하고 실제 interaction 분할을 3개에서 16개로 늘렸다. 정답은 모두 유지, 오답은 20% 표본 후 확률을 보정하고, 학습에 쓰지 않은 seed 16~23의 P 8개와 Q를 0.5:0.5로 혼합했다.
- V8+ (zobbo0408): V8 전체 예측을 기반으로 XGBoost/CatBoost/MLP 확률, 로짓, 평균·분산·차이, 상호작용, 사용자 내 rank/정규화 등 19개 meta 특징을 사용하는 XGBoost stacker 3개(seed 42/43/44)를 평균한다. V8의 고정 가중치와 달리 모델별 신뢰도를 비선형으로 학습한다.
- clean_fullranker는 별도 비교 모델이며 V8+에 직접 합쳐진 모델이 아니다. Review 제거 및 LightGCN candidate-only 정책의 효과를 확인하는 역할이다.

### V8+ 이후 개발 계획

1. V8 고정 혼합, 로컬에서 고른 고정 비중, V8+ stacker를 동일 평가 사용자에서 비교한다. stacker가 오르지 않으면 즉시 폐기한다.
2. 개선이 확인되면 사용자별 hit 차이와 bootstrap 신뢰구간을 계산하고, V8과 V8+ 두 CSV만 리더보드에서 비교한다.
3. 다음 경량 실험은 사용자 이력 길이·인기도·후보원 합의 정도에 따른 segment별 혼합 비중이다. V8 base 모델을 재학습하지 않고 캐시 예측만 사용한다.
4. 그다음 V8에 없는 우리 신호 중 ablation에서 유효했던 SASRec, Metadata Tower, Content-TFIDF, LightGCN candidate-only를 하나씩 V8 후보/특징에 추가한다. 각 신호는 candidate Recall과 final Recall을 분리 측정한다.
5. 새 신호 검증은 우선 3-fold 소규모로 하고, 효과가 확인된 조합만 마지막에 16-fold 전체 학습한다. 이 방식으로 장시간 학습을 최소화한다.
6. 최종 후보는 V8+ meta, segment blend, V8+새 신호의 세 계열로 제한해 보고서에서 단계적 개선을 설명한다.

## V8/V8+ 데이터 필드 활용 현황

- V8+ stacker 자체는 원본 데이터 필드를 직접 읽지 않고 V8 XGBoost/CatBoost/MLP 예측에서 만든 19개 meta 특징을 사용한다. 아래 원본 정보는 V8 base ranker를 통해 간접 반영된다.
- 사용 중: train user_id/item_id interaction, rating 평균 통계, timestamp 기반 순서·최근성·활동 기간·same-day·날짜 근접, title, categories, store, features 일부, price, average_rating, rating_number, details 중 Department와 Date First Available.
- 텍스트 활용: title+categories+store의 TF-IDF/LSA와 title+categories+store+features 앞 5개의 SentenceTransformer 임베딩, 제목의 수동 속성 태그, features의 소재 태그.
- 사용하지 않거나 거의 사용하지 않음: images, description, review title/text, helpful_vote, verified_purchase, main_category의 독립 특징, details의 Department/Date First Available 이외 항목, features 전체 문장의 세밀한 의미, rating 분포/분산과 사용자별 평점 선호.
- 모든 필드를 쓰는 것이 항상 좋은 것은 아니다. 기존 Review-TFIDF는 ablation에서 제거 시 점수가 올랐으므로 그대로 다시 넣지 않는다.
- 다음 후보는 fold 누수 없이 설계한다: (1) verified/helpful/rating의 집계 품질 신호, (2) description·details·전체 features의 구조화/임베딩, (3) 제공 이미지 임베딩, (4) 사용자별 카테고리·가격·평점 선호와 후보 간 일치. 먼저 3-fold에서 증분 효과를 검증한 뒤 유효한 것만 16-fold에 넣는다.

## 2026-11-19 V8+ local 전체 실행 결과

- V3/V5 feature fold 42,1~15 생성, V6 XGBoost+CatBoost, V7 MLP, V8 16-fold local과 V8+ 평가가 모두 정상 완료됐다.
- 이번 재현 V8 단독: XGBoost 0.07935, CatBoost 0.07727, MLP 0.08119, 기존 V7 비중 혼합 0.08047.
- V7 3-fold 혼합 0.07771→V8 16-fold 혼합 0.08047(+0.00276, +3.55%), bootstrap P=0.000으로 16-fold 효과가 재현됐다.
- V8 전체 grid 참고 최고는 cat 0.3, mlp 0.3에서 0.08112였다.
- stack-train 절반에서 고른 고정 비중은 cat 0.15, mlp 0.40이었고 train 0.08154, 독립 eval 절반 0.08158을 기록했다.
- 같은 eval 절반의 기존 V8 고정 비중은 0.08083이므로 튜닝 고정 비중은 +0.00075였다.
- adaptive XGBoost stacker는 eval 0.08008로 기존 V8보다 -0.00075, 튜닝 고정 비중보다 -0.00150 낮았다. 세 확률의 비선형 stacker는 폐기한다.
- 제출용 stacker 체크포인트는 생성됐지만 성능이 낮으므로 사용하지 않는다. 다음 final 코드는 cat 0.15/mlp 0.40의 튜닝 고정 비중을 기본으로 Q/P에 적용해야 한다.
- 해석: 이번 재현에서 MLP가 0.08119로 가장 강했고 CatBoost가 가장 약했기 때문에, 기존 cat 0.3/mlp 0.2보다 CatBoost를 줄이고 MLP를 늘리는 것이 타당했다.

## 2026-11-19 Integrated Ranker 구현

- 새 파일은 `scripts/zobbo0408_integrated_ranker.py`이며 이름에 V9를 사용하지 않는다.
- V8 후보 프레임과 XGBoost/CatBoost/MLP OOF 예측을 키로 결합하고, rating·timestamp·verified_purchase·helpful_vote 기반 신뢰도 특징을 추가한다.
- 제공 메타데이터 전체(title/category/store/features/description/details)의 TF-IDF+SVD, 제공 이미지 임베딩, 사용자별 카테고리·상점·가격 선호, 파일 순서의 양방향 다중 window 특징을 추가한다.
- 사용자 안 rank/z-score를 함께 만들며 외부 데이터는 사용하지 않는다.
- Review 원문 TF-IDF와 adaptive stacker는 이전 제거 실험 결과에 따라 사용하지 않는다.
- 실행은 아직 하지 않았고 원격 저장소에서 문법 검사만 통과했다.
- Integrated Ranker는 `--final-after-local --prepare-test` 실행 시 로컬 Recall@20을 먼저 출력한 뒤, 같은 캐시를 재사용하여 A+B 전체 사용자 학습으로 이어진다.
- 제출 단계는 XGBoost 3개, CatBoost 3개, MLP 3개(기본 seed 42/43/44)를 전체 학습 데이터로 다시 맞추고, 각 모델의 test 예측 9개를 개별 `.npy`로 보존한 뒤 고정 비중(cat 0.15, mlp 0.40)으로 합친다.
- V8 full-history test frame이 없으면 `--prepare-test`가 먼저 생성하며, 최종 CSV는 `submissions/`에 저장하고 unseen·중복·20개 형식을 자동 검증한다.
- 후보 확장: LightGCN을 fold-safe하게 다시 학습해 사용자당 기본 100개 후보를 추가한다. 기존 ablation 결과를 반영하여 LightGCN 점수는 랭커 특징으로 넣지 않고 후보 출처로만 사용한다.
- 안전 혼합: V8 B 사용자에서 기존 V8과 Integrated Ranker의 reciprocal-rank 혼합 비율 0.00~1.00을 탐색한다. 개선 폭 제한은 없으며, 조금이라도 높은 비율을 선택한다. 개선이 없으면 V8 100%로 되돌린다.
- 제출 단계에서는 기존 V8 top-20과 Integrated Ranker의 전체 후보 순위를 같은 방식으로 혼합한다. 따라서 로컬 검증 기준 성능 저하를 막되, 비공개 리더보드 상승 자체를 보장한다고 해석하지 않는다.

## 2026-11-19 OOM 및 디스크 대응

- 최초 Integrated Ranker 실행은 2,300만 행 전체 fold에 LightGCN 후보를 합치는 순간 Python RSS 약 25.2GB, 31GB RAM과 2GB swap 소진으로 커널 OOM 종료됐다.
- V8 16개 전체 fold 82.34GiB와 동일 데이터의 A/B 절반 82.34GiB가 중복 저장되어 있었다. A/B 32개를 확인한 뒤 전체 fold 원본 16개만 제거해 디스크 여유를 6.8GB에서 약 90GB로 확보했다. 제거한 원본은 휴지통 없이 삭제됐지만 A/B 데이터와 학습 표본은 남아 있다.
- Integrated Ranker는 전체 fold를 요구하지 않고 `_A.pkl`, `_B.pkl`을 직접 찾도록 변경했다. A 특징/표본 저장 후 메모리를 해제하고 B를 처리한다.
- 제출 test도 `zobbo0408_v8_test_half.py`가 A/B 사용자 절반을 각각 직접 생성한다. 각 절반을 통합 특징화·9모델 예측·저장한 뒤 메모리를 해제하고 다음 절반으로 넘어간다.
- 사용자 실행 방식은 여전히 한 명령이며, 로컬 Recall@20 → A+B 최종 학습 → test A/B 순차 예측 → 안전 혼합 → 제출 CSV 검증 순서로 완료된다.
- 추가 정리에서 fold 1~15의 A/B 복사본, 모든 과거 `A/Bpos`·`A/Bsub20`, 사용하지 않는 EASE/BPR/LightGCN/ALS/MultVAE/SLIM/SASRec/Metadata 체크포인트, V7_local·원본 이미지 다운로드 디렉터리를 제거했다.
- 보존: `o42_A/B`, `V6_local/ob_ui.npy`, `V8_local/pred8.npz`, V8 메타/문장 임베딩 캐시, `zobbo0408_image_embeddings.npy`, 로그와 Integrated Ranker 디렉터리.
- 정리 결과 `outputs/`는 약 100GB에서 5.8GB로 줄었고, 디스크 여유는 약 90GB에서 184GB로 늘었다(전체 사용률 69%). 삭제 파일은 재생성 가능하지만 휴지통 없이 제거되어 즉시 복구되지는 않는다.
- 메모리 절약형 재실행은 A 절반 LightGCN 후보 확장(기존 약 1,167만 행 → 1,227만 행)과 텍스트 임베딩 저장까지 진행된 뒤 09:51경 시스템 전체가 비정상 종료됐다. `last -x`는 세션을 `crash`로 기록했고, 해당 시점에 새 OOM·thermal·NVMe 오류나 정상 shutdown 기록은 없었다. 따라서 전원 단절/강제 리셋 또는 메모리 압박에 따른 시스템 정지 가능성이 있으나 로그만으로 단정할 수 없다.
- 재부팅 후 RAM 31GB 중 27GB available, swap 2GB 미사용, GPU 48°C로 정상이다. tmux와 Python 프로세스는 소멸했고 통합 text embedding 9.6MB만 완성 캐시로 남았다.
- 추가 메모리 수정: Preference Pack을 1,200만 행 프레임보다 먼저 생성하고, 전체 numeric DataFrame을 한꺼번에 `replace/fillna`하던 대형 복사를 제거했다. 새 `ip_` 열만 제자리 정리하며 단계별 실제 RSS를 로그에 출력한다.
- 세 번째 실행도 A 후보 확장 완료(`rss=7.21GiB`) 직후 GUI와 SSH가 동시에 멈췄다. 원인은 다음 단계의 Ordering 전체 희소행렬 곱, 특히 window 100의 중간 행렬 폭증으로 판단했다.
- Ordering을 `ORDER_USER_BLOCK=128` 사용자씩 계산하도록 변경했다. 각 블록은 필요한 후보 pair 점수만 꺼내고 이웃·점수 희소행렬을 즉시 삭제하므로 전체 `user×item` Ordering 행렬을 만들지 않는다.
- 하드 상한 `MAX_RSS_GIB=24.0`을 추가했다. 각 Ordering 블록 묶음과 rank 열 완료 후 RSS를 검사하며, 24GB를 넘으면 OS 전체가 멈추기 전에 `MemoryError`로 안전 종료한다.
- 사용자별 rank/z-score도 열 하나씩 계산하고 임시 rank·mean·std 배열을 즉시 해제하며 단계별 `[memory]` 로그를 남긴다.

## 2026-11-19 Integrated Ranker 첫 안정 실행 결과와 정책 변경

- 블록화 이후 메모리는 약 8~11GB로 안정됐고 train A/B 특징, 로컬 9모델, A+B 최종 9모델, test A의 9개 예측까지 완료했다. test B 기본 특징 생성 중 사용자가 실익이 없다고 판단해 직접 종료했다.
- 학습 데이터: A 2,461,390행, B 2,459,358행, 120개 특징. 선택 복잡도는 XGBoost 382 rounds, CatBoost 1,593 trees, MLP 5 epochs였다.
- 당시 로그는 Integrated 0.03796, V8 안전 혼합 최고 0.04084, Integrated weight 0.00이었다. B 사용자만 평가하면서 Recall 분모에 전체 사용자 정답을 넣은 표시 버그로 두 값이 약 절반으로 출력됐지만, Integrated가 V8보다 낮다는 상대 결론과 weight 0.00 선택은 변하지 않는다.
- 낮은 원인 가설: LightGCN 신규 후보의 기존 V8 열을 0으로 채워 분포가 어긋남, Integrated는 단일 o42 fold인데 V8은 16-fold, 한꺼번에 추가한 특징의 잡음, binary logloss와 Recall@20의 목적 불일치, 90% 학습 특징과 100% test 특징의 Q-map 보정 부재.
- 사용자 결정: 실험 과정과 새 모델 결과를 남기기 위해 앞으로 자동 V8 fallback을 사용하지 않는다. V8 및 혼합 grid는 진단용으로 출력하되 최종 선택은 항상 Integrated weight 1.00으로 강제한다.
- 코드 수정: B-half 로컬 평가 시 정답 분모를 실제 frame 사용자로 제한하여 Recall@20 표시를 바로잡고, `[selection-policy] forced=integrated` 로그와 함께 새 모델 100%를 제출 결과로 사용한다.

## 2026-11-19 Integrated Ranker Rankwise 설계

- 첫 Integrated Ranker의 핵심 약점(새 LightGCN 후보의 기존 V8 특징을 0으로 채운 문제)을 제거하기 위해 `scripts/zobbo0408_integrated_v8_features.py`를 추가했다.
- LightGCN을 V8 `FeatureBuilderV3`의 18번째 후보 출처로 등록한다. 후보 선택 전에 `s_lightgcn`을 계산하므로 새 후보도 RP3β, EASE, BPR, LSA/ST, GF-CF, iALS, UserKNN, same-day, 전이, Ordering, 날짜·속성·활동 통계 등 실제 V8 특징을 모두 받는다.
- LightGCN 원점수는 랭커에서 제외하고 `from_lightgcn` 출처 표시만 남겨 이전 ablation의 candidate-only 결론을 지킨다.
- `scripts/zobbo0408_integrated_ranker_rankwise.py`는 fold 42/1/2의 A 사용자 데이터를 학습하고 fold42 B 사용자로 검증하는 3-fold 구조다. 사용자 집합 A/B가 분리되어 검증 사용자 누수를 막는다.
- binary logloss 대신 XGBoost `rank:ndcg`, `ndcg@20`, top-k LambdaRank pair sampling을 사용해 사용자별 후보 순서를 직접 학습한다. seed 42/43/44를 평균하지만 최종 선택은 언제나 새 Rankwise 모델 100%다.
- 로컬 early stopping의 tree 수 중앙값으로 A+B 전체 fold를 다시 학습한다. test는 A/B 절반씩 생성·예측하며, rank/z/source 특징은 유지하고 raw 특징은 90% 이력 학습 분포에 quantile mapping한다.
- 새 파일들은 문법 검사를 통과했다. 전체 학습은 실행하지 않았다. 작은 LambdaRank smoke test는 PowerShell 원격 인용 오류로 실행되지 않았으며 코드 오류를 의미하지 않는다.

## 2026-11-19 Integrated Ranker Rankwise 실행 결과

- 전체 파이프라인이 오류 없이 완료됐고 실행 프로세스도 정상 종료됐다.
- 학습: fold 42/1/2, train 2,910,024행, validation 982,682행, 99개 특징.
- LambdaRank early stopping: seed42 574 rounds, seed43 700 rounds, seed44 693 rounds. 중앙값 693 rounds로 A+B 전체 최종 모델 3개를 재학습했다.
- 로컬 `Recall@20=0.07615`. 기존 재현 V8 약 0.081 수준보다 낮지만, 사용자 결정에 따라 fallback 없이 새 Rankwise 모델 결과를 그대로 생성했다.
- full-history test A/B V8+LightGCN 특징 생성, Q-map 보정, seed 42/43/44 예측 저장을 완료했다.
- 제출 파일: `/home/chan/DataScience/DataMining_TeamProject/submissions/1119_1242_zobbo0408_integrated_rankwise.csv` (약 4.1MB). `save_submission`의 사용자/20개/중복/범위/seen 검증을 통과했다.
- 모델: `outputs/zobbo0408_integrated_rankwise_models/ranker_seed{42,43,44}.json`; test 예측은 `test_{A,B}_seed{42,43,44}.npy`.
- 종료 후 RAM available 약 28GB, swap 0.65GB 사용, 디스크 여유 129GB로 정상이다.
- Kaggle 제출 결과: `1119_1242_zobbo0408_integrated_rankwise.csv`의 리더보드 Recall@20은 **0.08091**이었다. 기존 팀 최고 V8 제출 0.08252보다 -0.00161 낮지만, V8 fallback 없이 새 모델을 직접 평가한 유효한 개발 단계로 기록한다.

## 2026-11-19 sean237333 V9 비교 분석

- `origin/sean237333` 최신 커밋 `af7edf5`를 확인했다. 최고 제출은 `1118_2314_sean237333_V9_xgbF16_mlp160.4_w0.5.csv`, 리더보드 Recall@20 **0.08328**이다. 우리 Rankwise 0.08091보다 +0.00237이다.
- sean V9는 V8의 약 98개 특징에 FREEDOM-text+attr 점수 `fr_s`, 전체 상품 순위 `fr_rank`, 후보 내 순위 비율 `fr_rpct` 3개를 추가한다. 특히 `fr_rank`는 XGBoost gain 중요도 1위였고, fold 8개에서 로컬 0.08078→0.08225, fold 16개에서 FREEDOM 미사용 0.08130→사용 0.08304로 상승했다.
- V9는 interaction 분할 16개에서 정답 전부와 오답 20%를 표본해 학습하고, 표본 확률을 수학적으로 보정한다. XGBoost+FREEDOM 60%와 FREEDOM을 넣지 않은 MLP 40%를 섞어 오류 다양성을 확보했다. 로컬 혼합 점수는 0.08455다.
- 제출은 A/B 사용자 모델을 따로 학습하고, full-history test의 Q-map 예측과 학습에 쓰지 않은 8개 서브샘플 교차 예측 P를 0.5:0.5로 혼합한다.
- 우리 Rankwise는 fold 3개, XGBoost LambdaRank 3개만 사용하고 Q-map만 적용한다. LightGCN은 신규 후보 100개와 출처 표시만 제공하며 원점수는 버린다. 16-fold 학습, MLP 오류 다양성, 오답 표본 확률 보정, P 교차 예측, FREEDOM의 텍스트+속성 상품 그래프가 없다.
- 결론: 현재 Rankwise를 미세 조정하는 것보다 sean V9 구조를 새 기준선으로 재현하는 것이 우선이다. 1단계는 16-fold+FREEDOM 3특징+XGB/MLP 0.6:0.4+Q/P 0.5:0.5를 그대로 재현한다. 2단계에서만 우리 LightGCN 후보를 제거/추가 ablation하고, sean 실험 16의 FREEDOM top-50 신규 후보를 fold 16개 조건으로 검증한다.
- CatBoost는 FREEDOM 조합에서 로컬 성능을 낮췄으므로 기본 앙상블에서 제외한다. Ordering은 큰 점수 기여가 있지만 데이터셋 종속 artifact이므로 강화하지 않고 보고서에 일반화 한계를 별도로 기록한다.

## 2026-11-19 Integrated Ranker v2 구현

- 새 실행 파일은 `scripts/zobbo0408_integrated_ranker_v2.py`다. 팀 최고점 코드는 `origin/sean237333@af7edf5`에서 `scripts/zobbo0408_v9_base/`로 출처를 보존해 가져왔고, 우리 실행기는 해당 구현을 재사용한다.
- 기본 구조는 16-fold, 정답 전체+오답 20%, FREEDOM의 `fr_s`·`fr_rank`·`fr_rpct`, XGBoost(FREEDOM 특징 포함) 60%+MLP(기본 특징) 40%, 표본 확률 보정, Q/P 0.5:0.5다.
- 기존 대형 fold pickle을 요구하지 않는다. fold 하나와 A/B 사용자 절반 하나씩 특징을 만들고 표본 파일만 저장한 뒤 넓은 후보표를 해제한다. 중단 후 재실행하면 완료 캐시를 건너뛴다.
- `--mode prepare`는 16-fold 표본과 FREEDOM 캐시만, `--mode local`은 B1×fold 42/1/2 로컬 평가까지, `--mode final`은 전체 제출까지, `--mode all`은 전 과정을 연속 수행한다.
- final은 A/B 랭커를 별도로 학습하고 full-history Q를 두 랭커 평균으로 만든다. P는 fold 42,1~7에서 A 행을 B 모델, B 행을 A 모델로 교차 예측하며, 후보가 없던 fold는 0점으로 포함해 평균한다.
- CatBoost와 기존 LightGCN 후보 확장은 기본 구조에서 제외했다. 팀 실험에서 CatBoost는 FREEDOM 조합을 낮췄고, 우리 LightGCN 후보 Rankwise 제출은 LB 0.08091로 V9보다 낮았기 때문이다.
- 코드는 원격 가상환경에서 `py_compile`과 `--help` 검사를 통과했다. 실제 대규모 학습은 아직 실행하지 않았다. 빈 캐시 기준 RTX 3060 예상 시간은 약 4~6시간이며 디스크에는 표본·예측 캐시 수십 GB가 추가될 수 있다.

## 2026-11-19 Integrated Ranker v2 로컬 결과와 Sean V9 차이

- 16-fold 표본 준비와 A/B 랭커 학습이 완료됐다. B1×fold 42/1/2 Recall@20은 각각 0.08155/0.08439/0.08460, 합산 **0.08351**이다.
- 이전 Integrated Rankwise 0.07615보다 절대 +0.00736, 상대 약 +9.67% 개선됐다.
- Sean V9 로컬 0.08455보다는 -0.00104다. 설계는 16-fold+FREEDOM 3특징+XGB 0.6/MLP 0.4+Q/P 0.5로 같지만 학습 산출물은 동일하지 않다.
- 가장 분명한 차이는 오답 표본이다. 양쪽 코드가 표본 파일명의 CRC32를 난수 시드로 쓰며, Sean의 `sean237333_F16_o...`와 우리의 `fold...` 파일명이 달라 선택된 오답 20%가 달라졌다. 이에 따라 XGBoost tree 수와 MLP 선택 epoch도 달라졌다.
- Q-map 기준 150만 행과 P 8개 예측도 새 후보 프레임·새 모델로 다시 생성하므로 최종 CSV는 Sean 제출과 완전히 같지 않다.
- A XGBoost tree 수는 1756/1342/1754, A MLP epoch는 3/9/6/6/6이다. B XGBoost는 1555/1501/1367, B MLP는 9/8/7/6/9다.
- 현재 모델 학습과 Q 생성은 끝났고 P fold 예측이 진행 중이다. 로컬 최고점 미달 여부와 관계없이 모든 실행에서 제출 CSV를 생성한다.
- 상세 기록은 저장소 `docs/zobbo0408_integrated_ranker_v2.md`에 남긴다.

### Integrated Ranker v2 최종 리더보드 결과

- 제출 파일: `1119_2054_zobbo0408_integrated_ranker_v2.csv`
- 로컬 Recall@20: **0.08351**
- Kaggle 리더보드 Recall@20: **0.08342**
- Sean V9는 로컬 0.08455, 리더보드 0.08328이었다. v2는 로컬에서는 -0.00104 낮지만 리더보드에서는 +0.00014 높았다.
- 따라서 v2를 현재 확인된 팀 최고 리더보드 기준선으로 삼는다. 로컬과 리더보드의 순위가 뒤집혔으므로 0.0001 수준의 로컬 차이는 분할·표본 변동 범위일 수 있으며, 이후 모델은 여러 fold 결과와 실제 리더보드를 함께 판단한다.

## 2026-11-19 Interacted Ranker v3 구현

- 실행 파일은 `scripts/zobbo0408_interacted_ranker_v3.py`, 보조 모듈은 `zobbo0408_v3_features.py`와 `zobbo0408_v3_models.py`다.
- v2의 다중 후보에 FREEDOM Top-50과 SimpleX Top-50을 실제 신규 후보로 추가하고 LightGCN은 완전히 제거했다. 초기 구현에서 임의로 Top-80을 사용한 오류를 실행 전에 Top-50으로 수정했다.
- SimpleX 점수·순위·정규화·출처, 긍정/부정 의미 선호, Review-TFIDF, verified/helpful, 브랜드·카테고리·가격·평점 일치도를 추가했다.
- Ordering Artifact는 이전/다음 방향과 window 1·3·5·10·30·100, 지수 감쇠, 반복 등장, window별 순위, 가까운 사용자의 공통 소비량으로 확장했다.
- XGBoost·MLP·DCN-V2의 예측을 한 번 만든 뒤 0.05 간격으로 비중을 전수 탐색한다. 이력 길이와 취향 집중도에 따라 사용자별 비중을 조정하고, P-fold 불안정성이 높으면 최종 P 비중을 높인다.
- 로컬 최고점보다 낮아도 `--mode all`/`final`은 제출 CSV를 항상 생성한다.
- 원격 가상환경에서 세 파일의 `py_compile`과 실행기의 `--help` 검사를 통과했다. 실제 대규모 학습은 아직 실행하지 않았다.

## 2026-11-19 권영훈 V10 확인 및 v2/v3 비교

- `origin/kwonyeonghun` 최신은 `95f352f`, 실제 V10 구현 커밋은 `f3c5879`다. 원격 갱신만 했으며 `zobbo0408` 브랜치에는 병합하지 않았다.
- V10 리더보드는 **0.08382**로 현재 팀 최고다. 권영훈 V9 0.08287보다 +0.00095, 우리 Integrated Ranker v2 0.08342보다 +0.00040이다.
- V10은 V9의 유저당 647개 후보와 98개 기존 특징, 32개 fold, Q/P 0.5 혼합을 유지한다. FREEDOM은 신규 후보가 아니라 `fr_s`, `fr_rank` 두 랭커 특징으로만 사용한다.
- V10 랭커는 FREEDOM 특징을 넣은 XGBoost와 MLP, FREEDOM을 넣지 않은 기존 CatBoost를 혼합한다. 최종 실질 비중은 XGBoost 0.30, CatBoost 0.20, MLP 0.50이다.
- v2는 Sean V9 기반 16-fold, FREEDOM `fr_s`·`fr_rank`·`fr_rpct` 3개, XGBoost(FREEDOM) 0.60 + MLP(기본 특징) 0.40이다. 후보는 V10처럼 FREEDOM으로 늘리지 않는다.
- 미실행 v3는 권영훈 V10 분석 후 학습 fold를 32개(`42, 1~15, 24~39`)로 확장했다. P는 학습에 쓰지 않은 `16~23`을 사용한다.
- 랭커는 XGBoost·MLP·DCN-V2에 CatBoost를 추가했다. CatBoost에는 FREEDOM·SimpleX·리뷰·강화 Ordering을 넣지 않고 기존 기본 특징만 주어 오류 다양성을 유지한다.
- 네 랭커의 비중은 0%를 포함한다. 0.10 간격 전체 탐색 후 최고 조합 주변을 0.05로 재탐색하며, CatBoost가 방해되면 자동으로 비중 0%가 된다.
- 최고 고정 비중과 사용자별 동적 비중을 모두 평가하고 실제 Recall@20이 높은 정책만 Q/P 제출에 적용한다.
- FREEDOM·SimpleX Top-50 신규 후보와 v3 확장 특징은 그대로 유지한다. V10과 달리 신규 후보까지 추가하므로 아직 검증되지 않은 위험은 남아 있다.

### Interacted Ranker v3 첫 실행 오류 수정

- fold 42의 SimpleX 40 epoch와 기본 후보 생성까지 완료된 뒤 Review-TFIDF 후보쌍 계산에서 `ValueError: negative dimensions are not allowed`가 발생했다.
- 원인은 같은 사용자 희소 프로필을 대규모 후보 행 수만큼 fancy indexing으로 복제하면서 SciPy 내부 인덱스 크기가 넘친 것이며 RAM·디스크 부족은 아니었다.
- `_pair_sparse_rows`를 사용자별로 묶어 해당 사용자의 후보 아이템과만 희소 내적하도록 수정했다. 작은 희소행렬 정답 비교와 원격 `py_compile`을 통과했다.
- 저장된 `simplex_o42.pt`는 유지되므로 동일 명령어 재실행 시 fold 42 SimpleX 40 epoch는 다시 학습하지 않는다.

### Interacted Ranker v3 OOM과 메모리 절약 수정

- 재실행은 fold 42에서 약 1,227만 후보 행에 Ordering 특징을 붙이는 동안 RSS 약 29.8GB로 증가해 Linux OOM killer가 Python을 종료했다. tmux 세션이 사라진 것은 재부팅이 아니라 프로세스 종료 후 셸도 끝났기 때문이다.
- 후보·특징 생성, 로컬 검증, Q/P 제출 예측을 기본 1,000명 단위로 나누도록 수정했다.
- Ordering은 전체 36,043명의 점수 행렬을 매번 만들지 않고 현재 사용자 조각만 곱한다. 특징 열은 하나씩 삽입하지 않고 모아서 한 번에 결합한다.
- 학습 표본에서는 사용자별 후보 전체로 순위 특징을 만든 뒤 오답 80%를 제거하고, 메모리가 큰 리뷰 특징은 남은 표본에만 계산한다.
- 사용자별 후보가 조각 사이에서 갈라지지 않아 사용자 내 순위의 정의는 같다. 부동소수점 계산 순서에 따른 미세 차이는 가능하지만 모델 설계는 유지된다.
- 기본 옵션은 `--user-chunk 1000`이다. 31GB RAM에서 더 안전하게 실행하려면 500을 쓸 수 있으나 실행 시간은 늘어난다.

### Interacted Ranker v3 최종 결과

- 32개 fold 학습과 Q/P 제출 예측이 완료됐으며 제출 파일은 `1120_1839_zobbo0408_interacted_ranker_v3.csv`다.
- 356개 고정 비중 조합을 탐색한 결과 최고 로컬 Recall@20은 **0.08575**였다.
- 최적 고정 비중은 XGBoost 0.30, MLP 0.55, DCN-V2 0.10, CatBoost 0.05다.
- 사용자별 동적 혼합은 0.08557로 고정 혼합보다 낮아 최종 제출에는 고정 비중을 사용했다.
- 단독 점수는 XGBoost 0.08430, MLP 0.08421, DCN-V2 0.08336, CatBoost 0.08119였다. 낮은 비중의 DCN-V2와 CatBoost가 서로 다른 오류를 보완했다.
- Kaggle 리더보드 Recall@20은 **0.08490**이다. Integrated Ranker v2의 리더보드 0.08342보다 절대 +0.00148 상승했다.
- 제출 형식은 36,043명 전원, 사용자당 서로 다른 미관측 아이템 20개로 검증했다.

### v3 후보 출처 기여도 분석기

- `scripts/zobbo0408_v3_analization.py`를 별도 분석기로 추가한다. 모델 학습이나 후보 재생성 없이 v3의 32-fold×A/B 표본 캐시 64개를 한 파일씩 읽는다.
- 표본 캐시는 정답 후보 행을 전부 보존하므로 출처별 정답 포함률, 다른 출처가 찾지 못한 고유 정답, 출처 제거 시 후보 Recall 상한 감소량은 정확히 계산할 수 있다.
- RP3β·EASE·BPR·LSA·SentenceTransformer·GF-CF·iALS·UserKNN·same-day·Ordering·Mult-VAE·FREEDOM·SimpleX의 13개 모델 계열을 분석한다. Top-50/100처럼 같은 모델의 중첩 출처는 계열로 합쳐 중복 왜곡을 막는다.
- FREEDOM과 SimpleX가 기존 v2 후보 밖에서 추가로 찾은 정답을 각각 분리하며, 모델 계열 간 정답 Jaccard 중복률도 저장한다.
- 결과는 v3 캐시의 `analysis/` 아래 `summary.json`, 계열/원본 출처/중복/fold별 CSV로 저장한다. 오답은 20% 표본이므로 후보 행 수는 비교용이며 정답 기여 통계만 정확한 값으로 해석한다.

### v3 후보 출처 기여도 분석 결과

- 32-fold×A/B 분석은 재학습 없이 0.7분에 완료됐다. 누적 GT 분모 1,877,376개 중 전체 후보가 563,361개를 포함해 후보 상한 Recall은 **0.30008**이다.
- v2 계열 후보만의 상한은 0.28504이며 FREEDOM+SimpleX 신규 후보가 **+0.01504**를 추가했다. FREEDOM은 base 밖 +0.00962, SimpleX는 +0.00571이다.
- 엄격한 고유 정답 기여(delta)는 LSA +0.01825, iALS +0.01150, Mult-VAE +0.01142, BPR +0.01101, SentenceTransformer +0.00993, FREEDOM +0.00932, Ordering +0.00930, GF-CF +0.00885, EASE +0.00576, SimpleX +0.00542, same-day +0.00503, RP3β +0.00353, UserKNN +0.00251 순이다.
- Mult-VAE는 과거 최종 Recall 실험에서는 이득이 없었지만 후보 단계에서는 21,437개의 고유 정답을 찾았다. RecVAE로 즉시 제거하지 말고 RecVAE가 이 고유 정답을 얼마나 대체·추가하는지 비교해야 한다.
- Ordering은 적중 Recall 자체는 0.02167이지만 고유 기여가 0.00930이고 중복률이 0.571로 가장 독립적인 축 중 하나다. 다른 주요 협업 모델과 정답 Jaccard가 대체로 0.05~0.09이므로 후보 생성 강화의 우선순위가 높다.
- RP3β·EASE·GF-CF·UserKNN은 총 적중은 크지만 중복률이 0.92~0.97로 높다. 그래도 각자 고유 정답이 있어 재학습 없는 즉시 제거 근거는 부족하다.
- 최종 로컬 Recall 0.08575는 후보 상한 0.30008의 약 28.6%만 Top-20으로 올린 값이다. 후보 확대뿐 아니라 listwise 스태커와 Q/P 혼합 최적화가 v4의 핵심 병목이다.

### v3 Q/P 로컬 최적화 코드

- `scripts/zobbo0408_v3_qp_optimizer.py`를 추가했다. test Q/P에는 정답이 없으므로 이를 직접 튜닝하지 않고, 바깥 validation 정답을 숨긴 이력을 Q로 본 뒤 해당 이력을 다시 내부 분할해 P 여러 개를 만드는 leakage-free nested OOF 구조다.
- XGBoost·MLP·DCN-V2·CatBoost는 v3의 46개 체크포인트를 그대로 불러오며 재학습하지 않는다. 정답 누출 방지를 위해 내부 분할용 FREEDOM·SimpleX 후보 임베딩만 최초 1회 만들고 이후 캐시한다.
- 원점수 혼합과 사용자 내 percentile-rank 혼합을 각각 `Q:P=0:1~1:0`에서 기본 0.05 간격으로 탐색한다.
- 고정 혼합 외에도 사용자 이력 short(≤10), medium(11~24), long(≥25) 구간별 최적 비중을 학습해 실제 Recall@20이 더 높은 정책을 선택한다.
- 빠른 1-fold 기본 실행은 outer fold 42와 inner seed 16·17·18을 사용한다. 더 안정적인 확정 실험은 outer fold 42·1·2를 사용하며 시간이 더 걸린다.
- 결과는 `outputs/zobbo0408_interacted_ranker_v3/qp_local/qp_grid.csv`와 `qp_best.json`에 저장된다.

### v3 Q/P 빠른 1-fold 최적화 결과

- outer fold 42, inner seed 16·17·18에서 원점수 고정 혼합의 최고는 **Q 0.95 + P 0.05, Recall@20 0.08507**이다.
- Q 단독은 0.08446, P 단독은 0.08135, 기존 0.5:0.5는 0.08378이었다. 0.95:0.05는 Q 단독보다 +0.00061, 0.5:0.5보다 +0.00129 높다.
- 사용자 내 rank 혼합 최고는 Q 0.95 + P 0.05에서 0.08466으로 원점수 혼합보다 낮아 채택하지 않는다.
- 동적 raw 혼합은 0.08514로 고정 혼합보다 +0.00007뿐이다. medium 이력 8,429명은 Q:P=0.95:0.05, long 이력 582명은 0.45:0.55였고 short 이력 사용자는 0명이어서 short 결과 0은 의미가 없다.
- 동적 혼합 이득이 매우 작고 outer fold 하나뿐이므로 즉시 채택하지 않는다. 우선 캐시를 재사용해 0.01 간격으로 0.90~1.00 부근을 세밀화하고, outer fold 1·2에서도 방향이 유지되는지 확인한다.

### v3 Q/P 0.01 간격 세밀 탐색 결과

- outer fold 42, inner seed 16·17·18의 캐시를 재사용해 0.01 간격으로 탐색을 완료했다.
- 고정 원점수 혼합 최고는 **Q 0.95 + P 0.05, Recall@20 0.085070**으로 0.05 간격 결과와 동일하다.
- 사용자 이력별 동적 원점수 혼합은 **Recall@20 0.085206**이다. medium 이력은 Q:P=0.95:0.05(0.085112), long 이력은 0.43:0.57(0.085702)이다. short 구간은 대상 사용자가 없어 결과가 의미 없다.
- 동적 혼합은 고정 0.95:0.05보다 +0.000135 높지만 outer fold 하나에서 얻은 작은 차이이므로 과적합 가능성이 있다. v3 재혼합에는 우선 더 안정적인 고정 Q:P=0.95:0.05를 기준으로 삼고, 가능하면 outer fold 1·2로 재검증한다.
- percentile-rank 기반 동적 혼합은 0.084935로 원점수 혼합보다 낮아 제외한다.

### v3 Q/P 최적 비율 적용

- `zobbo0408_interacted_ranker_v3.py`의 기본 최종 혼합을 기존 사용자별 적응형 P 비중에서 **고정 Q:P=0.95:0.05**로 변경했다.
- `--qp-mode fixed|adaptive`를 추가했으며 기본은 `fixed`, `--p-weight` 기본값은 0.05다. 기존 적응형 방식은 비교 실험을 위해 `--qp-mode adaptive`로 보존한다.
- Q/P 예측 캐시를 그대로 재사용할 수 있어 `--mode final` 실행에서는 후보·랭커를 다시 계산하지 않고 최종 혼합과 제출 CSV를 다시 생성한다.
- 리더보드 검증 결과: 고정 Q:P=0.95:0.05 제출 `1120_2205_zobbo0408_v3_q95_p05.csv`는 **0.08427**로, 기존 V3의 **0.08490**보다 0.00063 하락했다.
- 코드·Git diff와 캐시 시각을 확인한 결과 후보, 특징, 4개 랭커, Q/P 원본 예측은 기존 V3와 동일하고 최종 Q/P 혼합 정책만 변경됐다. 기존 V3는 단순 0.5:0.5가 아니라 P 기본 0.50에 사용자별 불안정성·이력 길이를 반영하고 0.25~0.80으로 제한한 적응형 혼합이었다.
- outer fold 42 하나에서 찾은 고정 0.95:0.05가 실제 test 분포로 일반화되지 않았다. 따라서 V3의 안정 기준은 기존 adaptive 정책과 LB 0.08490으로 되돌리고, Q/P 최적화는 여러 outer fold 검증 없이는 채택하지 않는다.

## Interacted Ranker v4 구현

- 신규 파일은 `scripts/zobbo0408_interacted_ranker_v4.py`와 `scripts/zobbo0408_v4_features.py`이며 V3 실행 및 캐시와 완전히 분리된다.
- 최종 Q/P 정책은 실제 리더보드에서 더 안정적이었던 기존 V3의 **사용자별 적응형 혼합**을 사용한다. P 기본값 0.50에 예측 불안정성과 이력 길이를 반영하고 최종 P 비중을 0.25~0.80으로 제한한다.
- Ordering Artifact는 이전/다음 방향과 정확한 거리 `±1, ±2, ±3, ±5, ±10, ±30, ±100`을 각각 별도 점수 특징으로 보존한다. 거리 감쇠를 사람이 정하지 않고 32개 OOF fold에서 랭커가 각 거리의 유효성을 학습한다.
- Ordering 신규 후보는 14개 방향·거리에서 관측된 상품에 IDF를 적용하고 여러 거리에서 반복될수록 강화한 균등 집계 점수의 Top-100이다. 정확한 거리별 점수, 방향, 반복 횟수, 가까운 사용자의 공통 소비량도 특징으로 제공한다.
- 기존 Mult-VAE를 유지하면서 composite-prior RecVAE를 추가하고 RecVAE Top-50/100 후보와 점수·순위 특징을 생성한다. 로컬 로그에는 전체 후보 상한, Mult-VAE 제거, RecVAE 제거, 두 모델 중복 및 고유 기여를 따로 출력한다.
- FREEDOM 상품 그래프를 텍스트+속성에서 **텍스트+속성+이미지**로 확장했다. 이미지는 대회 `item_meta.jsonl`에 제공된 URL로 만든 `zobbo0408_image_embeddings.npy`만 사용한다. 19,547개 중 19,192개 상품에 유효한 이미지 임베딩이 있으며 이미지가 없는 355개는 임의 이웃을 만들지 않는다.
- 기존 XGBoost·MLP·DCN-V2·CatBoost에 LambdaRank listwise 랭커를 추가한다. 각 fold에서 정답과 강한 오답 후보를 그룹 단위로 학습하고, 로컬에서 listwise 비중 0.00~0.40을 탐색한다.
- v3 기여도 분석을 근거로 완전히 중첩되는 작은 Top-k 출처 비트를 제거하고, 고유 기여가 가장 작았던 UserKNN 후보 출처를 기본 후보 조합에서 제외한다. LSA·iALS·Mult-VAE·BPR·ST·FREEDOM·Ordering·SimpleX 등 고유 기여가 확인된 모델 계열은 유지한다.
- V4 cold run은 이미지 FREEDOM 32-fold 재학습과 RecVAE 32-fold 학습이 필요하므로 RTX 3060 기준 약 8~16시간을 예상한다. 이후 캐시 재실행은 훨씬 짧아진다.
- 고정 Q:P=0.95:0.05가 리더보드에서 0.08427로 하락한 결과를 반영해 V4 기본값을 `--qp-mode adaptive --p-weight 0.50`으로 수정했다. Ordering·RecVAE·이미지 FREEDOM·LambdaRank 구성에는 변화가 없다.

### V4 첫 실행 중단 원인

- 32개 fold의 A/B 표본 생성은 fold 39까지 모두 정상 완료됐고 캐시가 보존됐다.
- 중단은 첫 XGBoost A 랭커 학습 시작 시점에 발생했다. 학습 행렬은 35,717,151행 × 183특징이며, 12GB RTX 3060에서 남은 GPU 메모리 3.90GB보다 추가 요청 6.09GB가 커 `cudaErrorMemoryAllocation`이 발생했다.
- 시스템 RAM 부족이나 디스크 부족이 아니며, 종료 후 RAM 가용량은 약 28GB, 디스크 여유는 약 64GB였다.
- 재실행 전 XGBoost 전용 오답 표본을 현재의 절반 수준으로 줄여 모든 정답은 유지하고 유효 음수 표본율을 20%→10%로 낮춘 뒤, 예측 확률 보정에도 10%를 반영하는 방식이 가장 안전하다. 필요하면 `max_bin`도 256→128로 낮춰 GPU 여유를 확보한다.

### V4 GPU 메모리 절약 수정

- XGBoost는 모든 정답 행을 유지하고 기존 20% 오답 표본 중 절반만 결정적으로 남겨 유효 오답률을 10%로 낮춘다. XGBoost 예측 확률 보정도 10%에 맞춰 수정했다.
- XGBoost `max_bin` 기본값을 256에서 128로 낮췄다. 실행 옵션은 `--xgb-negative-keep 0.50 --xgb-max-bin 128`이다.
- MLP의 기본 오답 유지율도 0.50이므로 XGBoost용 축소 캐시를 그대로 공유한다. 같은 파일을 별도 이름으로 중복 저장하지 않아 약 15GB의 추가 디스크 사용을 피한다.
- 이미 완료된 V4 32-fold A/B 표본과 RecVAE·이미지 FREEDOM 캐시는 그대로 재사용하며, 재시작 시 후보·특징 준비 단계는 건너뛴다.
- 첫 메모리 절약 재실행은 OOM이 아니라 XGBoost 설정 불일치로 중단됐다. 학습 QuantileDMatrix는 `max_bin=128`이지만 검증 QuantileDMatrix가 기본 `256`으로 생성되어 `Inconsistent max_bin (256 vs. 128)` 오류가 발생했다. 검증 행렬 생성에도 동일한 `max_bin=128`을 명시해야 한다.
- XGBoost용 축소 캐시 32개, 총 약 14GB는 모두 정상 생성됐으며 재사용 가능하다. 아직 XGBoost 모델 체크포인트는 생성되지 않았다.
- 공용 팀 모듈은 수정하지 않고 V4 내부에 `train_xgb_v4` 전용 학습 함수를 추가했다. 학습·검증 QuantileDMatrix와 Booster 모두 `max_bin=128`을 명시하므로 불일치 오류가 재발하지 않는다. seed 42·43·44, 최대 6000 rounds, early stopping 200 설정은 기존과 동일하다.

## V4 랭킹 병목 및 팀 최신 브랜치 분석 (2026-11-21)

### V4 현재 결과

- 후보 상한 Recall은 V3 0.30008에서 V4 **0.31418**로 +0.01410 증가했지만 최종 로컬 Recall은 V3 0.08575에서 V4 **0.08482**로 -0.00093 하락했다.
- 후보 기여는 Mult-VAE hit 0.08969/unique 0.01094, RecVAE hit 0.05130/unique 0.01078, 강화 Ordering hit 0.02024/unique 0.00397이다. 좋은 정답 후보를 추가로 찾았지만 Top-20으로 올리지 못했다.
- 최적 랭커 비중은 XGBoost 0.45, MLP 0.15, DCN-V2 0.10, CatBoost 0.30, listwise 0.00이다. 새 LambdaRank listwise는 모든 양수 비중에서 하락해 자동 제외됐다.
- V4는 새로운 Top-100 출처를 여러 개 더해 사용자당 후보 수가 크게 늘었다. 후보 상한만 보고 넓힌 결과 새 오답이 더 많이 들어와 랭커 난도가 증가한 것이 핵심 문제다.

### 팀원 최신 브랜치

- `origin/kwonyeonghun` 최신 `0ea3876`: V12 L3AE-Qwen 후보 단독 LB 0.08490, V12+zobbo0408 V3 RRF 앙상블 LB **0.08567**(현재 팀 최고 기록). L3AE-Qwen Top-100은 실제 신규 후보가 사용자당 약 19개뿐이고 기존 후보보다 정밀도가 1.43배였다. 후보 점수 `s_l3q`도 함께 제공해 XGBoost가 새 후보를 구별했다.
- V12 로컬은 V10 대비 교차 선택 +1.16%, LB +1.29%였다. XGBoost 단독 +3.0%, MLP도 상승했으며 최종 CatBoost 비중은 0, MLP 0.4였다.
- 권영훈의 순위 목적 XGBoost/LambdaMART 실험은 32-fold에서도 binary XGBoost보다 약했고 혼합 비중 최적값이 0이었다. V4 listwise 실패와 같은 결론이므로 단순 순위 손실 교체는 중단한다.
- FREEDOM sampled-softmax와 Ordering 이웃 사용자 그래프는 하락했다. Ordering은 사용자 표현 전파가 아니라 상품별 이웃 카운트/거리 특징으로 유지해야 한다.
- 리뷰 그래프 FREEDOM은 단독 후보 성능은 올랐지만 랭커 개선은 +0.39%로 판정 기준에 못 미쳤다. 이미지도 권영훈의 기존 FashionCLIP 분석에서 텍스트 이상의 정보가 거의 없었다.
- `origin/sean237333`은 11월 19일 V9 이후 신규 커밋이 없고, `origin/gnoesj`도 11월 16일 이후 신규 실험이 없다.

### 다음 수정 우선순위

1. V4의 listwise 랭커를 제거한다. 같은 정보에서 손실만 순위 목적으로 바꾸는 방법은 우리와 권영훈 실험 모두 실패했다.
2. 이미지 FREEDOM은 주력에서 제외하고 텍스트+속성 FREEDOM을 기준으로 되돌린다. 이미지는 별도 ablation으로만 남긴다.
3. RecVAE와 강화 Ordering 후보 Top-100을 그대로 쓰지 말고 OOF에서 Top-K(10/20/30/50/100)별 **신규 후보 정밀도와 최종 Recall 변화**를 측정해 고정한다. 후보 상한보다 한 자리당 정밀도를 기준으로 선택한다.
4. 권영훈 V12의 L3AE-Qwen Top-100과 `s_l3q`/전체 상품 순위를 V4 후보·특징에 통합한다. 팀에서 로컬과 LB 개선이 모두 검증된 가장 높은 우선순위다.
5. 고정 랭커 가중합 대신 leakage-free OOF 스태커를 만든다. A 모델이 B 사용자에 낸 XGB/MLP/DCN/Cat 예측과 B 모델이 A 사용자에 낸 예측을 모아, 모델 점수·후보 출처·rank bin·사용자 이력·상품 인기도를 입력으로 하는 작은 binary XGBoost 메타 랭커를 학습한다.
6. 메타 랭커에는 출처별 OOF 정밀도 특징을 추가한다. `(출처, 출처 내 순위 구간, 사용자 이력 구간, 상품 인기도 구간)`의 정답률을 다른 fold에서 계산해, RecVAE·Ordering처럼 고유 정답은 많지만 잡음도 많은 후보를 구분한다.
7. 메타 랭커 학습에는 1차 랭커가 높게 평가했지만 틀린 OOF 후보를 hard negative로 사용한다. 기존 V4 listwise처럼 원시 rank proxy를 쓰지 않고 실제 OOF 오답을 사용하며, binary 목적은 유지한다.
8. 최종적으로 강도가 비슷하고 목록이 다른 V3/V12/새 모델만 RRF로 결합한다. V12+V3의 0.08567은 즉시 재사용 가능한 기준이며, 약한 모델을 섞으면 V11처럼 이득이 거의 없다는 원칙을 따른다.

## Interacted Ranker v5 구현 (2026-11-21)

- 신규 파일은 `scripts/zobbo0408_interacted_ranker_v5.py`와 `scripts/zobbo0408_v5_features.py`다. 현재 실행 중인 V4와 V3/V4 캐시는 수정하지 않으며 V5 결과는 `outputs/zobbo0408_interacted_ranker_v5/`에만 저장한다.
- V5는 V4보다 로컬 성능이 높고 리더보드에서 검증된 V3의 XGBoost·MLP·DCN-V2·CatBoost 체크포인트를 그대로 재사용한다. 새로운 32-fold 대형 표본 파일을 만들지 않아 디스크 수십 GB와 기본 랭커 재학습 시간을 피한다.
- 권영훈 브랜치 `origin/kwonyeonghun`의 V12(commit `0ea3876`)에서 검증된 **L3AE-Qwen Top-100 후보 아이디어와 수식**을 출처를 명시해 재구현했다. 대회가 제공한 상품명·카테고리·브랜드·특징·설명만 Qwen3-Embedding-4B로 인코딩하며 외부 interaction/review 데이터는 사용하지 않는다.
- 후보는 V3 원본 출처를 유지하고 L3AE-Qwen, RecVAE, 정확한 거리 Ordering을 추가한다. V3 source bit 위치를 그대로 복원한 뒤 신규 bit를 뒤에 붙여 기존 V3 랭커의 `src` 특징 의미가 변하지 않게 했다.
- 이미지 FREEDOM과 LambdaRank는 V4 실험 및 팀원 실험에서 효과가 확인되지 않아 주력 경로에서 제거했다. FREEDOM은 V3와 동일한 텍스트+속성 버전이다.
- L3AE·RecVAE·Ordering의 후보 K는 로컬 OOF에서 L3 `20/50/100`, RecVAE `10/30/50/100`, Ordering `10/30/50/100` 조합을 비교한다. 다른 출처에서도 나온 후보는 유지하고 해당 출처에만 의존하는 후보를 K로 거른 뒤 Recall@20을 측정한다.
- 최종 선별기는 LambdaRank 대신 **OOF binary XGBoost 메타 랭커**다. 입력은 네 기본 랭커의 점수·사용자 내 순위·합의도, 후보 출처와 출처 수, L3AE/RecVAE/Ordering/FREEDOM/SimpleX/Mult-VAE 순위, 사용자 이력·상품 인기도·리뷰 선호 특징이다.
- 출처별 신뢰도는 `(출처, 출처 내 순위 구간, 사용자 이력 구간, 상품 인기도 구간)`의 OOF 적중률을 smoothing해 별도 특징으로 제공한다. 메타 랭커의 오답은 기존 랭커가 높게 평가했지만 실제로 틀린 후보 80개와 무작위 후보 20개를 사용자·fold별로 선택한다.
- 메타 랭커 검증은 사용자를 두 부분으로 나눠 서로 반대쪽에서 학습한 모델로 예측하는 cross-fitting 방식이다. 검증 fold 42·1·2는 `(fold, 사용자)` 단위로 순위와 Recall을 계산해 fold가 섞이는 누수를 막는다.
- 과거 모델보다 낮을 때 자동으로 과거 모델을 선택하지 않는다. V5 메타 랭커를 항상 선택하고 V3 고정 혼합 점수는 비교 로그로만 남긴다.
- 최종 Q/P는 리더보드에서 안정적이었던 V3 adaptive 정책을 유지한다. V5 로컬 완료 후 선택된 후보 K와 메타 모델을 그대로 전체 Q/P test 예측에 사용한다.
- 디스크 절약을 위해 V5는 거대한 fold 표본을 복제하지 않는다. 생성물은 Qwen 임베딩, 약 0.76GB의 L3AE 의미 행렬, 압축된 로컬 메타 후보 캐시, 메타 모델, Q/P 예측이다.
- `python -m py_compile`과 `--help`, 후보 source 23개 등록 및 V3 bit 위치 일치 검사를 통과했다. Qwen 다운로드·L3AE 계산·로컬 Recall 학습은 현재 V4 실행을 방해하지 않도록 아직 실행하지 않았다.

## V5 랭커 강화 연구 및 다음 수정 후보 (2026-11-21)

### 현재 V5의 주요 한계

- 메타 랭커 학습은 V3 A 모델이 예측한 B 평가 사용자 일부와 fold 42·1·2에 한정된다. V3 B 모델이 A 사용자에 낸 OOF 예측까지 합치면 누수 없이 사용자 수와 양성 표본을 거의 두 배로 늘릴 수 있다.
- 현재 XGBoost 메타 랭커는 후보를 한 행씩 독립적으로 판단한다. 같은 사용자의 다른 후보가 무엇인지, 후보가 사용자의 어느 과거 상품과 특히 비슷한지 직접 비교하지 않는다.
- 리뷰 선호 특징은 사용자의 전체 긍정·부정 이력을 평균한 프로필 중심이다. 여러 취향을 가진 사용자의 특정 후보와 가장 가까운 과거 상품이 평균 과정에서 희석될 수 있다.
- hard negative는 기존 네 랭커의 고정 혼합 상위 80개를 한 번 선택한다. 새 메타 모델이 실제로 Top-20에 잘못 올린 후보를 다시 채굴하지 않으므로 학습 목표가 최종 오류와 완전히 일치하지 않는다.
- 후보 K 조합과 메타 성능을 같은 OOF 결과에서 선택하므로 작은 과적합 가능성이 있다. 사용자 절반에서 K를 선택하고 반대 절반에서 평가하는 cross-selection이 필요하다.

### 가장 가치가 큰 강화 순서

1. **전체 A/B 양방향 OOF 메타 학습**
   - A용 기본 모델로 B 전체 사용자를, B용 기본 모델로 A 전체 사용자를 예측해 합친다.
   - 사용자 분리 cross-fitting을 유지하므로 누수 없이 메타 학습량을 약 두 배로 늘린다.
   - 후보 K, source calibration, 메타 하이퍼파라미터는 반대 사용자 절반에서 선택·평가하는 cross-selection으로 정한다.
2. **DIN 방식의 후보-이력 주의집중 특징**
   - 각 후보와 사용자의 과거 상품을 Qwen 의미 임베딩·협업 임베딩으로 비교한다.
   - 후보별 `가장 가까운 1개`, `상위 3/5개 평균`, `최근 상품 가중 평균`, `긍정 리뷰 Top-k`, `부정 리뷰 Top-k`, `긍정-부정 margin`을 추가한다.
   - 브랜드·카테고리·소재 일치도도 전체 평균뿐 아니라 후보와 가장 유사한 과거 상품 기준으로 계산한다.
   - DIN(KDD 2018)의 핵심처럼 후보마다 다른 사용자 관심 표현을 만들어, 평균 사용자 프로필의 취향 희석 문제를 보완한다.
3. **2단계 동적 hard-negative mining**
   - 1차 메타 랭커 학습 후 실제 OOF 예측에서 틀린 Top-20과 21~100위 오답을 다시 뽑아 2차 랭커를 학습한다.
   - 가장 어려운 오답만 사용하면 잠재적 양성을 잘못 누를 수 있으므로 `Top-20 오답 + 21~100 semi-hard + 무작위`를 섞는다.
   - Hard Negative Sampling 이론 연구에서 작은 K일수록 더 어려운 음수가 Top-K 목적과 밀접하지만, hardness를 조절해야 한다는 결과를 반영한다.
4. **PRM/DLCM 방식의 후보 집합 문맥 재랭커**
   - XGBoost 메타 랭커가 만든 Top-100만 입력으로 사용한다.
   - 후보 100개의 메타 특징과 초기 순위에 1~2층 self-attention을 적용해 후보끼리 직접 비교하고, 기존 메타 점수에 residual 보정값을 더한다.
   - V4 LambdaRank 실패를 반복하지 않도록 학습 손실은 binary BCE를 주목적으로 유지하고, 후보 집합 문맥만 신경망으로 추가한다.
   - PRM(RecSys 2019)과 DLCM(SIGIR 2018)은 기존 랭커 뒤에서 상위 목록의 후보 간 상호작용을 사용해 재정렬하는 구조다.
5. **연속적인 출처별 OOF 보정**
   - 현재 구간별 적중률 특징에 source별 isotonic/Platt calibration을 추가한다.
   - 모델 점수·출처 순위를 사용자 내 percentile, top-20과의 점수 차이, 네 랭커 순위 분산, 출처 합의 수로 변환해 후보 신뢰도를 더 직접 표현한다.
6. **최종 앙상블은 강한 시스템끼리만**
   - 강화 V5가 로컬에서 V3/V12와 비슷한 수준이면서 목록 중복이 낮을 때만 V12+V3 방식의 RRF를 적용한다.
   - 약한 모델을 RRF에 넣는 것은 V11에서 거의 효과가 없었으므로 자동 포함하지 않는다.

### 보류할 방법

- LambdaRank/일반 listwise loss 단순 재도입은 우리 V4와 권영훈 실험 모두 최적 비중 0이어서 보류한다.
- DCN-V2·CatBoost를 단순히 하나 더 혼합하는 것보다, 후보-이력 attention과 후보 집합 context가 현재 빠진 정보다. DCN-V2는 기존 특징 교차 expert로 유지하되 주력 신규 축으로 보지 않는다.
- MMoE는 사용자별 expert 선택에 적합하지만 현재 메타 XGBoost도 비선형 gate 역할을 한다. 먼저 위의 새로운 입력 정보를 추가하고, 그 뒤에도 사용자군별 성능 차이가 크면 작은 MoE gate를 비교한다.

### 참고 연구

- Zhou et al., Deep Interest Network, KDD 2018: 후보에 따라 달라지는 사용자 이력 attention.
- Pei et al., Personalized Re-ranking for Recommendation, RecSys 2019: Transformer로 추천 목록 내 후보 간 상호작용을 모델링.
- Ai et al., Deep Listwise Context Model, SIGIR 2018: 기존 랭커의 상위 결과 문맥을 이용한 refinement.
- Wang et al., DCN-V2, WWW 2021: 명시적 고차 특징 교차와 low-rank mixture.
- Shi et al., On the Theories Behind Hard Negative Sampling for Recommendation, WWW 2023: controllable hard negative와 Top-K 목적의 관계.
- Zhang et al., RankFlow, SIGIR 2022: 다단계 후보 생성·랭킹의 분리 학습 문제와 단계 간 정보 전달.

## Interacted Ranker v5 고급 랭커 통합 (2026-11-21)

- 사용자의 요청에 따라 `전체 A/B 양방향 OOF`, `후보군별 전문가`, `DIN 후보-이력 비교`, `2단계 hard negative`, `Top-100 문맥 재랭커`를 V5 실행 흐름에 모두 구현했다.
- 신규 모듈 `scripts/zobbo0408_v5_advanced.py`를 추가했다. 기존 V5 실행·특징 파일과 함께 총 세 파일로 구성된다.
- OOF 표본은 V3 A 모델로 B 전체 사용자를, V3 B 모델로 A 전체 사용자를 예측한다. 기본 fold는 42·1·2이며 사용자 기준으로 다시 둘로 나눠 반대쪽에서 학습한 고급 랭커로만 평가한다.
- 전체 후보 행을 복제하면 디스크와 RAM이 폭증하므로 각 `(fold, 사용자)`에서 정답 전부, 기존 혼합 상위 hard negative 80개, 무작위 negative 20개만 `local_oof_samples_ab.pkl`에 저장한다. 최종 Recall은 모델 학습 후 전체 후보를 다시 스트리밍 생성하여 계산한다.
- 전문가 랭커는 collaborative(RP3β/EASE/BPR/GF-CF/iALS/UserKNN), content(L3AE/FREEDOM/ST/LSA), latent(Mult-VAE/RecVAE/SimpleX), ordering(강화 Ordering/기존 Ordering/same-day) 네 XGBoost로 나뉜다.
- 네 전문가 예측과 기존 특징을 1차 gate가 결합한다. 1차 gate가 실제 OOF에서 틀리게 높인 Top-20, 21~60위 semi-hard, 무작위 오답을 다시 사용해 2차 binary gate를 학습한다.
- DIN 특징은 Qwen 임베딩을 128차원으로 압축한 의미 공간과 SimpleX item embedding을 사용한다. 후보별 과거 상품 유사도 Top-1/3/5, 최근 이력 가중 유사도, 긍정·부정 리뷰 유사도와 margin, 브랜드·leaf category·상위 category 일치율을 계산한다. 모든 이력은 해당 fold의 보이는 history만 사용한다.
- 최종 문맥 재랭커는 2차 gate Top-100 후보의 특징과 초기 순위를 2층 Transformer self-attention으로 비교한다. BCE를 주목적으로 유지하고 기존 gate logit에 residual 보정만 더하므로 V4의 LambdaRank 단순 재시도와 다르다.
- 후보 K는 전체 후보 스트리밍 cross-fit 예측에서 L3AE 20/50/100, RecVAE 10/30/50/100, Ordering 10/30/50/100을 탐색한다. 선택된 K로 전체 OOF 표본을 거른 뒤 최종 전문가·gate·context 모델을 다시 학습한다.
- 최종 Q/P 생성에서는 동일한 고급 랭커 bundle과 source precision encoder를 불러와 각 사용자 후보 Top-100을 문맥 보정하고 V3 adaptive Q/P로 제출을 만든다.
- `python -m py_compile`, `--help`, 작은 CPU 가상 데이터의 전문가→2단계 gate→Transformer→예측 구조 검사를 통과했다. 가상 검사 결과 400개 후보 모두 유한한 예측값을 출력했다.
- 실제 Qwen/L3AE/OOF 학습은 현재 실행 중인 V4를 방해하지 않도록 실행하지 않았다. 기본 3-fold 전체 A/B 로컬은 RTX 3060에서 약 8~16시간, 로컬+최종 Q/P 전체는 약 16~30시간으로 예상한다. 생성물은 대략 10~20GB 범위를 예상하므로 실행 직전 디스크 재확인이 필요하다.

## V4 최종 예측 종료 상태 (2026-11-21~22)

- V4 Q 예측과 P fold 16~23의 8개 예측은 모두 정상 완료됐다. `Q_test.pkl`과 `P_16.pkl`~`P_23.pkl`이 보존되어 있으므로 후보 생성·랭커 예측을 다시 수행할 필요가 없다.
- 11월 21일 23:34:08에 `average_p`가 P 파일 8개를 동시에 읽어 결합하는 마지막 단계에서 시스템 OOM killer가 Python PID 1040854를 종료했다. 당시 anon RSS는 약 29.9GB였고 31GB RAM과 2GB swap이 거의 소진됐다.
- 제출 CSV와 `run_metadata.json`은 생성되지 않았다. 원인은 모델이나 예측 실패가 아니라 최종 병합의 메모리 사용 방식이다.
- 다음 조치는 `average_p`와 Q/P join을 사용자 또는 key chunk 단위의 누적 합·제곱합 방식으로 바꾼 뒤 `--mode final`을 재실행하는 것이다. 기존 Q/P 캐시를 재사용하므로 예상 소요 시간은 수십 분 이내다.

## V4 Q/P 병합 메모리 절약 수정 (2026-11-22)

- 원인: `P_16`~`P_23`의 약 3천만 행 예측 8개를 pandas로 한꺼번에 합치면서 RAM이 약 30GB까지 증가해 OOM 종료됨.
- 수정: `zobbo0408_interacted_ranker_v4.py`에 `--mode merge` 추가.
- 동작: P 파일을 하나씩 정렬·누적하여 평균/표준편차를 계산하고, 마지막에 Q와 합쳐 제출 CSV를 생성함.
- 재사용: 이미 생성된 `Q_test.pkl`, `P_16.pkl`~`P_23.pkl`을 그대로 사용하므로 모델 학습과 test 예측은 다시 하지 않음.
- 예상 RAM: 대략 4~10GB 이내(기존 약 30GB 대비 감소).
- 실행 로그: `outputs/feature5_logs/62_v4_memory_safe_merge.log`

```bash
OPENBLAS_NUM_THREADS=1 python -u scripts/zobbo0408_interacted_ranker_v4.py \
  --mode merge \
  --qp-mode adaptive \
  --p-weight 0.50 \
  --p-folds 16 17 18 19 20 21 22 23 \
  --submission-name zobbo0408_interacted_ranker_v4 \
  2>&1 | tee outputs/feature5_logs/62_v4_memory_safe_merge.log
```

## V5 메모리 안전성 재점검 및 수정 (2026-11-22)

- 과거 종료 원인인 대형 pandas 결합을 V5에서도 제거했다.
- 로컬 OOF 학습 데이터는 각 사용자 chunk를 `local_oof_shards/`에 즉시 저장한다. 모든 DataFrame을 리스트에 보관하지 않고, 마지막에 열별 NumPy 배열을 한 번만 할당해 순차 조립한다.
- Top-100 문맥 재랭커는 전체 float32 복사본과 전체 유효행 복사본을 동시에 만들지 않는다. 256개 그룹씩 평균·표준편차를 누적하고 정규화한다.
- 최종 Q/P는 `P_16`~`P_23`을 하나씩 읽어 합·제곱합·개수만 누적한다. `--mode merge`로 완성된 캐시만 다시 병합할 수도 있다.
- 기본 안전값: `user_chunk=250`, hard/random negative=`50/10`, context groups=`10,000`, context batch=`16`.
- V5 전체 실행도 기존 V3 `final_submission` 대신 메모리 절약 최종 생성 함수를 사용한다.
- 원격 문법 검사와 새 옵션 확인을 통과했다. 점수의 완전한 동일성보다는 OOM 방지를 우선하므로, 기존 초안 기본값(80/20, context 20,000)보다 메타 랭커 표본이 줄었다.

```bash
OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 python -u scripts/zobbo0408_interacted_ranker_v5.py \
  --mode all \
  --user-chunk 250 \
  --meta-hard-negatives 50 \
  --meta-random-negatives 10 \
  --context-max-groups 10000 \
  --context-batch 16 \
  --submission-name zobbo0408_interacted_ranker_v5 \
  2>&1 | tee outputs/feature5_logs/63_v5_memory_safe_all.log
```

## V5 실행 전 디스크 정리 (2026-11-22)

- 사용자 승인에 따라 V5가 사용하지 않는 과거 산출물만 삭제했다.
- 삭제: V4 `samples/`, `predictions/`, `simplex/`, `qmap_reference.pkl`, `freedom_image/`, `models/`; V3 `predictions/`, `qp_local/`.
- 확보 공간: 약 93GB. 디스크 여유 공간은 31GB에서 124GB로 증가했고 사용률은 95%에서 79%로 감소했다.
- 유지 확인: V3 `samples/`, `models/`, `simplex/`; V4 `recvae/`; integrated v2 `freedom/`; Hugging Face, uv, pip 캐시.
- 삭제된 캐시는 복구되지 않지만, 완성된 V4 제출 CSV는 로컬 노트북과 저장소 `submissions/`에 유지했다.

## V4 리더보드 결과 (2026-11-22)

- 제출 파일: `1122_0054_zobbo0408_interacted_ranker_v4.csv`
- Kaggle Recall@20: **0.08463**
- 기존 V3 최고 리더보드 점수 `0.08490`보다 `0.00027` 낮다.
- 결론: V4는 후보 상한과 기능을 확장했지만 최종 랭커가 추가 후보를 충분히 선별하지 못해 V3를 넘지 못했다. 따라서 현재 제출 기준 최고 모델은 V3이며, V5에서는 후보 확장보다 전문가 랭커·2단계 hard negative·Top-100 문맥 재랭킹의 선별력 개선을 우선 검증한다.

## Sean V10 최신 브랜치 비교 (2026-11-22)

- `origin/sean237333` 최신 커밋 `353fe58`, V10 제출 커밋 `2fddaad`를 확인했다.
- Sean V10 리더보드 Recall@20은 `0.08466`이며 Sean V9 `0.08328` 대비 `+0.00138`이다.
- V10 구조: 기존 후보 + L3AE-Qwen 신규 후보(유저당 약 19개), 127개 특징, 새 데이터로 재학습한 XGBoost와 MLP를 `0.6:0.4`로 혼합, Q/P를 `0.5:0.5`로 혼합한다.
- 로컬 검증은 기존 42·1·2뿐 아니라 독립 3·4·5까지 6 folds로 확인했다. 개선은 주 fold보다 독립 fold에서 크게 나타났고, 전체 6 folds 평균은 약 `+0.94%`였다.
- V5와 공통: L3AE-Qwen 후보, 긍정·부정 리뷰 의미 선호, verified/helpful, 가격·평점 선호.
- Sean V10에만 있고 V5에 없는 유효 특징:
  - 상품 판매 기간과 사용자 활동 기간의 `overlap`, `gap`, 기간 내부 리뷰 비율
  - 선물 구매·사이즈 불만 비율, 동일 상품 변형 구매 수, 부서 선호 비율
  - 긍정 상품만/부정 상품만 투입한 평점 조건부 EASE 점수
- 가장 중요한 구조 차이: Sean은 신규 후보와 신규 특징 전체로 MLP를 직접 재학습했다. 현재 V5는 V3 기본 XGBoost/MLP/DCN/CatBoost 예측을 재사용하고 그 위에 전문가와 gate를 학습하므로, 새 특징이 기존 신경망 표현에 직접 반영되지 않는다.
- V5 개선 우선순위:
  1. Sean의 life/txt/rating-conditioned EASE 특징을 V5 DIN/meta 특징에 추가.
  2. 신규 후보·전체 특징을 직접 학습하는 `expanded XGBoost + expanded MLP` 전문가를 추가.
  3. 기존 V3 점수와 Sean식 expanded 점수를 안전 기준 전문가로 유지하고 V5 gate가 선택하도록 구성.
  4. 후보 K와 gate 검증을 42·1·2뿐 아니라 3·4·5까지 6 folds로 확대하고 평균 및 fold 일관성으로 선택.
  5. 복잡한 전문가/문맥 재랭커가 단순 expanded XGB+MLP보다 실제로 높은 경우에만 최종 적용.

## V5 Sean V10 통합 개선 (2026-11-22)

- Sean 최신 브랜치 V10(`0.08466`)의 검증된 요소를 V5에 통합했다.
- 추가 특징: 사용자·상품 활동 기간 overlap/gap/inside, 선물·사이즈 언급 및 리뷰 길이, 동일 상품 변형 구매 수, 부서 선호 비율, 긍정/부정 interaction만 사용한 EASE 점수·차이·결측 표시.
- 신규 후보와 전체 확장 특징을 직접 학습하는 `expanded XGBoost`와 `expanded MLP` 전문가를 추가했다. 기존 collaborative/content/latent/ordering 전문가와 함께 2단계 Gate에 입력한다.
- 기본 검증 folds를 `42,1,2`에서 `42,1,2,3,4,5`로 확장해 Sean 실험에서 발견된 주 fold 편향을 줄였다.
- 6 folds로 데이터가 증가하므로 hard/random negative 기본값을 `35/5`, user chunk를 `250`, context groups를 `10,000`, context batch를 `16`으로 제한했다.
- XGBoost 학습은 QuantileDMatrix(max_bin=128)를 사용하고, expanded MLP는 전체 정규화 행렬을 만들지 않고 batch별 정규화·학습한다.
- RSS가 24GB를 넘으면 운영체제 OOM 전에 명시적 `MemoryError`로 중단하도록 안전장치를 추가했다. 생성된 shard와 모델 캐시는 유지된다.
- OOF 조각은 디스크 shard로 즉시 저장하며, 최종 Q/P는 한 파일씩 누적 병합한다.
- 실제 전체 학습은 실행하지 않았다. 원격 문법 검사, 가상 데이터의 XGBoost/MLP 검사, 전문가→2단계 Gate→문맥 재랭커→저장/재로드 검사를 통과했다.

```bash
OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 python -u scripts/zobbo0408_interacted_ranker_v5.py \
  --mode all \
  --meta-folds 42 1 2 3 4 5 \
  --meta-hard-negatives 35 \
  --meta-random-negatives 5 \
  --user-chunk 250 \
  --memory-limit-gb 24 \
  --expanded-mlp-epochs 12 \
  --context-max-groups 10000 \
  --context-batch 16 \
  --submission-name zobbo0408_interacted_ranker_v5 \
  2>&1 | tee outputs/feature5_logs/65_v5_sean_integrated_memory_safe.log
```

# V5 후보·랭커 특징 강화 (2026-11-22)

- 대상: `scripts/zobbo0408_interacted_ranker_v5.py`, `zobbo0408_v5_features.py`, `zobbo0408_v5_advanced.py`
- 후보 생성: 4~5점 리뷰에 구매 인증·도움 수를 가중한 긍정 이력과 1~2점 부정 이력을 분리했다. 최근 3·5·10개 및 전체 이력 EASE 점수, 브랜드·세부 카테고리·가격대 조건부 인기도를 결합한 `profile_100` 후보를 추가했다.
- 후보 예산: 짧은/긴 이력과 취향 폭에 따라 L3AE, RecVAE, Ordering, Profile, FREEDOM, SimpleX의 허용 순위를 다르게 하며, 두 모델 이상이 동의한 후보는 항상 보존한다.
- OOF 신뢰도: 기존 `출처×순위×이력 길이×인기도` 정밀도에 폴드별 표준편차·최저 정밀도를 추가했다. Ordering은 이전/다음 방향과 거리 ±1·2·3·5·10·30·100을 각각 학습한다.
- 랭커 특징: 최근 3·5·10개와 장기 취향 차이, 후보군 내부 상대 점수, 모델 순위 합의, 후보군 브랜드/카테고리 밀도, 핵심 특징 교차항을 추가했다.
- 학습 목적: 사용자별 양성 기여를 균등화하고 Top-20 및 Top-100의 어려운 음성 후보에 더 큰 가중치를 주는 Recall@20 지향 가중 학습을 XGBoost와 확장 MLP에 적용했다.
- 메모리: 후보 배치를 384→192로 줄였고, 기존 V5 캐시와 새 특징이 섞이지 않도록 `feature2` 캐시 경로를 사용한다.
- 검증: 세 파일의 로컬/원격 `py_compile` 및 원격 import를 통과했다. 전체 학습은 실행하지 않았다.

## V5 실행 경로 오류 및 재발 방지

- 첫 실행은 약 7시간 후 `V4._base_fold_embedding`이 없다는 오류로 중단됐다. 원인은 현재 V4에 없는 과거 내부 별칭을 V5가 호출한 구현 실수였다.
- V4 import 전에 원본 V2의 `fold_embedding`과 `full_embedding`을 보관해 사용하는 방식으로 수정했다. 실제 fold 42 FREEDOM 캐시 반환까지 확인했다.
- 장시간 학습 전에 필수 V3/V4 함수, 후보 출처 비트 및 메모리 설정을 검사하는 `preflight()`를 추가했다.
- 실제 첫 사용자 후보·특징 경로를 먼저 확인하는 `deep_preflight()`와 `--preflight-only` 옵션을 추가했다. 한 번 성공하면 `deep_preflight_feature2.ok` 표식을 재사용한다.
- 축소 검증 완료: 리뷰/상품 로더, ProfileCandidatePack 구성, 후보군 상대 특징, OOF 정밀도·Ordering 안정성, 메타 특징 164개, Recall@20 가중 전문가/게이트/문맥 랭커, 기본 FREEDOM fold 호출.
- 사용자가 직접 실행하기로 했으므로 Codex가 시작한 깊은 사전검사 프로세스는 종료했다. 전체 deep preflight 완료 여부는 아직 확인되지 않았다.

## V5 OOF 캐시 복구 (2026-11-23)

- 두 번째 실행은 6폴드 로컬 스트리밍까지 완료한 뒤 `KeyError: r_l3q`로 종료됐다. 원인은 용량 절약형 OOF 캐시에 후보 게이트가 요구하는 `r_l3q`, `r_recvae`, `r_order_v4`를 저장하지 않은 것이었다. 메모리/OOM 오류는 아니다.
- 향후 compact 캐시에 세 원시 순위와 `eval_fold`를 항상 저장하도록 수정했다.
- 기존 876개/약 867만 행 샤드는 삭제하거나 다시 생성하지 않는다. 저장된 percentile 순위와 파일명의 fold를 이용해 누락 열을 복원하고 `local_oof_samples_ab_feature2.pkl`로 저장한다.
- `--resume-candidate-k 20 10 10` 옵션을 추가했다. 이미 완료한 후보 탐색 결과를 재사용해 약 6시간 30분짜리 로컬 스트리밍을 건너뛴다.
- 복구 캐시에서 후보 상한, 기존 V3 fallback, V5 advanced 랭커 Recall@20을 동일 후보로 비교하는 `[ranker-diagnosis]`를 추가했다. 이를 통해 낮은 점수가 후보 부족인지 랭커 순위 실패인지 분리한다.
- 재실행 시 `--rebuild-local-cache`를 사용하면 안 된다.

## V5 커밋과 V6 교훈 (2026-11-23)

- V5 세 파일을 커밋 `1fac6d3`(`feat: 다중 후보·전문가 랭커 기반 V5 구현 및 실패 원인 분석`)으로 `zobbo0408` 브랜치에 푸시했다. 다른 미커밋 V3/Integrated Ranker 파일과 분석 스크립트는 포함하지 않았다.
- 권영훈 최고 모델 0.08567과 Sean 최신 모델을 단순 앙상블한 결과가 0.08560으로 소폭 하락했다는 팀 공유가 있었다. 이는 두 모델의 정답과 오류가 많이 겹치며, 약한 모델의 점수를 고정 비율로 섞으면 강한 모델의 올바른 순서가 희석될 수 있음을 뜻한다.
- V6에서는 모델 수를 늘리는 대신 OOF 기준 후보 합집합 상한, Top-20 Jaccard, 고유 정답 획득/손실과 사용자 구간별 이득을 먼저 측정한다. 보완성이 없는 모델은 후보 전용 또는 특징 전용으로 제한한다.
- V5 분포 불일치 해결 방향: 출처별 후보를 균형 있게 포함한 250~400개 1단계 학습, 전체 후보 예측에서 실제 오답 Top-100을 다시 채집하는 2단계 학습, 독립 사용자 검증 해시, V3 점수에 residual만 더하는 안전 혼합을 사용한다.

## Interacted Ranker V6 구현 (2026-11-23)

- 신규 파일: `scripts/zobbo0408_interacted_ranker_v6.py`, `scripts/zobbo0408_v6_advanced.py`.
- 목표는 V5의 후보 상한 부족이 아니라 **학습 후보와 실제 전체 후보의 분포 불일치**로 발생한 랭커 붕괴를 직접 해결하는 것이다.
- OOF fold는 `42, 1, 2`를 사용한다. 각 fold에서 사용자별 양성 후보를 전부 유지하고, 각 후보 출처의 상위 항목과 서로 다른 쉬운 음성을 섞어 80개를 1단계 학습 표본으로 만든다. 따라서 같은 사용자가 세 fold에서 서로 다른 약 240개 후보를 보게 된다.
- 1단계 교차 검증 랭커로 전체 후보를 다시 예측하고, 실제 상위 오답·V3 상위 후보·출처별 후보를 사용자당 80개씩 채집해 2단계 학습 표본을 만든다. V5처럼 작은 학습 후보 안에서만 hard negative를 고르는 문제를 피한다.
- 최종 점수는 V3 기본 랭커를 버리지 않고 `V3 순위 + V6 residual 순위`로 혼합한다. OOF에서 `alpha=0.00~0.40`을 탐색하고 최소 `0.00010` 이상 개선하지 못하면 `alpha=0`으로 되돌린다.
- 로그에는 후보 상한, V3 Recall@20, V6 Recall@20, alpha별 Recall@20, Top-20 Jaccard, V3/V6 고유 정답 수가 기록된다. 단순 앙상블이 실제로 보완적인지 수치로 확인한다.
- 검증 사용자 선택은 기존 사용자 parity와 독립적인 64비트 해시를 사용하며, 학습/검증 양쪽에 양성과 음성이 모두 존재하는지 확인한 뒤 학습한다.
- 메모리 보호: 후보 생성은 사용자 chunk 단위, V6 예측은 최대 15만 행 단위, OOF/2단계 표본은 shard 단위로 저장한다. 기존 V5의 24GiB RSS 상한과 GPU 캐시 해제를 그대로 사용한다.
- 재시작 보호: pickle/JSON은 임시 파일에 완전히 쓴 뒤 원자적으로 교체한다. 중단 시 반쪽짜리 shard를 정상 캐시로 오인하지 않는다.
- V6 캐시와 모델은 `outputs/zobbo0408_interacted_ranker_v6/`에 격리되어 V5/V3 결과를 덮어쓰지 않는다.
- 전체 학습은 사용자가 직접 실행한다. 구현 단계에서는 로컬 및 원격 문법 검사와 API 대조만 수행한다.
- OOF 최적 혼합 비율이 `alpha=0`이면 V6가 V3에 아무 기여도 하지 못한 것으로 판정한다. 이때는 실패 상태와 검증 결과만 `run_metadata.json`에 기록하고 중복된 제출 CSV는 생성하지 않는다. `alpha>0`일 때만 V3+V6 제출 파일을 만든다.

## V3 사용자별 Top-100 전달 파일 (2026-11-25)

- 팀원의 V12/V13 후보 앙상블 요청에 따라 V3가 각 사용자에게 예측한 1~100위 상품과 점수를 내보내는 `scripts/zobbo0408_v3_top100_export.py`를 추가했다.
- 기존 Top-20 제출 CSV로는 21~100위를 복원할 수 없다. V3의 Q/P 예측 파일은 정리되어 없어졌으므로 기존 V3 모델·SimpleX·fold 캐시를 재사용해 test 추론을 다시 수행한다. 모델을 새로 학습하지는 않는다.
- `run_metadata.json`에 기록된 실제 최고 V3 설정을 그대로 사용한다: P folds 16~23, 랭커 비중 XGB/MLP/DCN/CatBoost=`0.30/0.55/0.10/0.05`, 고정 Q/P=`0.95/0.05`.
- 출력 1: `submissions/*_zobbo0408_v3_top100.csv.gz`. 컬럼은 `user_id,item_id,rank,final_score,q_score,p_score`이고 총 36,043×100=3,604,300행이다.
- 출력 2: 동일 배열을 압축한 `submissions/*_zobbo0408_v3_top100.npz`. Python 앙상블에서 CSV보다 빠르게 읽을 수 있다.
- 모든 사용자에 정확히 100개, 순위 1~100, 중복 없음, train에서 본 상품 없음 조건을 저장 전에 검사한다.

## Interacted Ranker V7 구현 (2026-11-26)

- V5·V6는 활성 실험 경로에서 제외한다. 실패 원인은 Sean 코드를 참고한 사실 자체가 아니라 후보 전체 분포와 재랭커 학습 표본의 불일치 및 지나친 구조 변경이었다.
- V7은 리더보드 `0.08490`의 V3 Top-100과 순서를 고정 기준으로 유지한다. Sean의 V5·V6 후속 스택은 import하지 않지만, V3 자체가 과거 팀 기반 코드를 포함하므로 그 계보까지 완전히 제거한 것은 아니다.
- 신규 후보는 팀 측정에서 정답 밀도가 높았던 L3AE-Qwen Top-100과 리뷰 텍스트 상품 그래프 기반 FREEDOM-R Top-50만 추가한다.
- 랭커는 공유 가중치와 멤버별 스케일을 사용하는 TabM 방식의 작은 MLP 앙상블이다. 기존 V3를 대체하지 않고 `(1-eta)×V3 순위 + eta×보정 확률`의 잔차만 더한다.
- fold `42,1,2` 교차 예측으로 `eta=0.00~0.40`을 탐색한다. `eta=0`도 포함되므로 새 랭커가 좋지 않으면 V3 Top-20이 유지된다.
- 로컬과 최종 예측 모두 V3/L3AE/FREEDOM-R의 동일한 후보 합집합을 사용하며, 음수 일부만 뽑지 않고 후보 전체를 학습해 V5·V6의 분포 불일치를 방지한다.
- 메모리 보호: 사용자 250명/점수 192명 단위 처리, L3AE float16 행렬 캐시, fold별 후보 pack 저장, CUDA 객체 즉시 해제, 사용자 묶음 상한 검사, 최소 빈 디스크 24GiB 검사.
- 신규 파일: `scripts/zobbo0408_interacted_ranker_v7.py`, `docs/zobbo0408_interacted_ranker_v7.md`.
- 원격 RTX 3060 환경에서 `py_compile`, preflight, 실제 V3 함수 서명 및 TabM 출력 형태 검사를 통과했다. 전체 학습은 실행하지 않았다.
- V7의 3-fold 교차검증에서 최적 `eta=0`이 선택되면 신규 후보·TabM이 V3에 기여하지 못한 것으로 판단한다. 이 경우 제출용 전체 재학습과 CSV 생성을 건너뛰고 `run_metadata.json`에 `stopped_no_residual_gain`을 기록한 뒤 프로세스를 종료한다.

### V7 실행 결과 (2026-11-27)

- 교차검증 최적값은 `eta=0.38`로 0이 아니어서 최종 학습과 제출 파일 생성을 진행했다.
- V3 anchor Recall@20 `0.0857472`에서 V7 `0.0859051`로 `+0.0001579` 상승했다.
- fold별로는 fold 42에서 eta 0.38이 기준보다 낮았고, fold 1에서 개선됐으며 fold 2는 소폭 개선됐다. 따라서 평균 개선은 확인했지만 안정적인 상승이라고 단정하기 어렵다.
- 제출 파일: `submissions/1127_0046_zobbo0408_interacted_ranker_v7.csv`.
- 36,043명 전원, 사용자당 서로 다른 미관측 상품 20개, 유효 item ID를 검증했다.
- 노트북 복사본: `C:\Users\user\Documents\ChatGPT\데이터사이언스\1127_0046_zobbo0408_interacted_ranker_v7.csv`.
- 리더보드 제출 결과는 `0.08457`로 V3 `0.08490`보다 `-0.00033` 하락했다.
- 로컬 개선 `+0.0001579`는 세 fold 합계 정답 7개 차이에 불과했다. fold 42/1/2의 정답 변화는 각각 `-1/+7/+1개`로 fold 1에 편중됐다. 21개 eta 조합 중 최고값을 고르며 작은 우연을 선택한 것으로 판단한다.
- V7 제출은 원래 V3와 사용자당 평균 2.05개가 달라졌지만, V7 Top-20 720,860개 전부가 V3 Top-100 안의 상품이었다. L3AE/FREEDOM-R이 V3 Top-100 밖에서 추가한 신규 후보는 최종 Top-20에 0개 들어갔다.
- 따라서 V7의 실제 동작은 신규 정답 후보 추가가 아니라 TabM으로 V3 Top-100 내부를 재정렬한 것이며, 강한 V3 Top-20 순서를 희석해 리더보드가 하락했다.
- 로컬 fold의 V3 순위는 fold 모델에서 직접 생성했지만 최종은 원래 V3 Top-20과 재추론 21~100위를 붙인 anchored 파일을 사용해 학습/적용 순위 분포도 완전히 같지 않았다.
- 결론: V7은 활성 후보에서 제외한다. 새로운 후보가 실제 Top-20에 진입하지 못하는 한 V3 내부 재정렬을 다시 시도하지 않는다.

### 팀원 최신 브랜치 확인 (2026-11-27)

- `kwonyeonghun`: 최신 `eabf76e`(11/25), V13 패키지. V12에 정확한 FREEDOM-R Top-50을 후보·특징으로 넣는 구조이며 새 완료 결과는 아직 브랜치에 없다.
- `sean237333`: 최신 `37bf7ab`(11/27). V12와 원래 V3의 상위 100 점수를 사용자별 z-score로 결합한 제출 파일을 추가했다. 대리 6-fold 실험에서 상위 100 z 결합이 상위 20 RRF보다 XGB+MLP 조합 기준 `+0.97%`였지만 실제 V12+V3 리더보드 결과는 아직 기록되지 않았다.
- `gnoesj`: 최신 `7ad60a7`(11/26). 상위 100 RRF, Ordering 재진단, 목록 Transformer 재랭커, 학교 GPU의 V13 실행 준비를 추가했다. Ordering 확장과 Transformer 재랭커는 효과가 없었고, V13 본 실행 결과는 대기 중이다.
- 현재 확인된 팀 최고는 V12+V3 상위 20 RRF의 `0.08567`이다.

### Top-100 팀 모델 결합 코드 (2026-11-27)

- V7 하락 후 신규 재랭커 학습을 중단하고, 완성된 강한 모델의 내부 순서를 유지하는 제출 단계 결합 도구 `scripts/zobbo0408_top100_fusion.py`를 작성했다.
- V3+V12 입력 시 Top-100 z-score 결합 3종(비중 1:1, 0.7:1, 1.3:1)과 RRF 대조군을 한 번에 생성한다.
- V13 입력이 추가되면 V13+V3 네 조건과 V13+V3+V12 두 조건을 함께 생성한다.
- 원본 제출 Top-20과 입력 Top-100의 1~20위가 완전히 같은지 검사한다. 점수 누락·순위 불일치는 순위를 기준으로 안전하게 복구하고 기록한다.
- 모든 사용자의 Top-100 수, 중복, 이미 본 상품, 상품 ID 범위를 검사하며 결과 설정은 `outputs/zobbo0408_top100_fusion/manifest.json`에 저장한다.
- 관련 문서: `docs/zobbo0408_top100_fusion.md`. 구현 단계에서는 전체 앙상블을 실행하지 않는다.
- 첫 실행에서 `1126_1333_zobbo0408_v3_top100_anchored.csv.gz`가 최고 V3(`1120_1839`)가 아니라 Q/P 재조정 제출(`1120_2205`)과 36,043명 전원 정확히 일치함을 확인했다. 결합 도구는 `--reference`의 검증된 원본 Top-20을 강제로 복원하고 기존 21~100위 중 중복을 제거해 채우도록 수정했다.

### V12+V3 Top-100 결합 결과 (2026-11-27)

- 권영훈에게 전달받은 `V12_top100.csv.gz`를 입력으로 사용했다. V12는 36,043명 전원, 사용자당 100개이며 원본 V12 Top-20과 정확히 일치했다.
- V3 Top-100은 최고 V3 원본 Top-20으로 36,043명 전원을 재고정한 뒤 결합했다.
- 생성한 제출 파일 4개는 모두 36,043명, 사용자당 중복 없는 미관측 상품 20개 조건을 통과했다.
- `z_v121_v31`: 사용자당 팀 최고 V12+V3 RRF와 평균 18.808개 일치.
- `rrf_v121_v31`: 사용자당 팀 최고와 평균 18.825개 일치하는 대조군.
- `z_v121_v30.7`: 사용자당 팀 최고와 평균 18.797개 일치.
- `z_v121_v31.3`: 사용자당 팀 최고와 평균 18.760개 일치.
- z-score 1:1과 RRF 1:1은 사용자당 평균 19.527개가 같아 약 0.473개만 달랐다.
- 리더보드 상승은 보장할 수 없다. 우선 실험 후보는 z-score 1:1이며, RRF 1:1은 검증된 기존 방식과 비교하기 위한 대조군이다.

### V13 FREEDOM-R 재현 준비 (2026-11-27)

- V12+V3 Top-100 z-score 1:1 제출 결과는 `0.08560`으로 기존 팀 최고 RRF `0.08567`보다 낮았다. 단순 비중 변경 파일은 추가 제출하지 않는다.
- 권영훈 브랜치의 다른 PC용 V13 패키지 커밋 `eabf76e9e4bbd0a55f84c47b53fc19040c3be235`를 `/home/chan/DataScience/DataMining_TeamProject_v13`에 detached worktree로 고정했다.
- V13은 V12 후보에 리뷰 텍스트 그래프 기반 FREEDOM-R Top-50을 추가하고 `s_frr`, `frr_rank` 특징을 랭커에 넣는다.
- 현재 `zobbo0408` 브랜치와 V13 원본을 섞지 않는 실행기 `scripts/zobbo0408_v13_reproduction.py`를 작성했다. 원본 V13 알고리즘은 변경하지 않는다.
- 실행 단계는 `smoke`(약 10~20분), `gate`(fold 42·1·2 V12/V13 비교, 약 1~2시간), `full`(약 15~18시간)로 분리했다.
- gate의 사전 기준은 V13이 V12보다 상대 `+0.6%` 이상이다. 미달이면 전체 실행과 제출 파일 생성을 진행하지 않는다.
- 현재 환경은 RTX 3060 12GiB, RAM 31GiB, 남은 디스크 약 83GB이다. smoke와 gate는 가능하지만 원본 전체 실행에 필요한 150GB에는 부족하므로 gate 통과 후 추가 정리가 필요하다.
- 현재 가상환경의 numpy, pandas, scipy, scikit-learn, torch, xgboost, lightgbm, sentence-transformers, transformers 버전은 V13 요구사항과 일치한다.
- 관련 문서: `docs/zobbo0408_v13_reproduction.md`.

### V13 스모크 및 디스크 정리 (2026-11-27)

- V13 스모크는 약 15분 만에 전 단계가 정상 완료됐다. 작은 300명 표본에서 gate는 V12 `0.05096` → V13 `0.05520`, local은 V12 `0.05520` → V13 `0.06157`이었으나 환경 점검용 결과이므로 실제 성능 근거로 사용하지 않는다.
- 전체 V13 실행 공간을 확보하기 위해 실패한 V5·V6, 하락한 V4·V7, 과거 Integrated Ranker 캐시, V3 재학습용 `samples/`, V13 스모크 임시 결과를 삭제했다. 약 92GB를 확보했다.
- 삭제는 영구적이며 해당 과거 모델을 다시 학습하려면 fold 표본을 재생성해야 한다.
- V3의 최종 모델, Q-map, SimpleX, 예측 캐시, 분석·정책 파일과 모든 제출 CSV는 유지했다.
- V13의 리뷰 bge 임베딩, 상품 bge 임베딩, 메타 배열 등 gate/full에서 재사용할 캐시는 유지했다.
- 정리 후 디스크 여유는 `173GB`(사용률 70%)로, V13 원본의 전체 실행 요구량 150GB를 충족한다.

### V13 실제 3-fold gate 결과 (2026-11-27)

- 프로세스는 정상 종료됐으며 실행 중인 V13 프로세스는 없다.
- fold 42·1·2 기반 XGBoost 비교에서 V12 Recall@20 `0.0798924`, V13 `0.0810838`을 기록했다.
- 절대 개선은 `+0.0011914`, 상대 개선은 `+1.49%`로 사전 기준 `+0.6%`를 통과해 `go=True`가 됐다.
- 95% 신뢰구간은 `[-0.00007, +0.00248]`, `P(차이≤0)=0.034`로 기록됐다.
- 후보 안 정답은 V12 `8,696/29,409(29.6%)`에서 V13 `8,927/29,409(30.4%)`로 231개 증가했다.
- FREEDOM-R 전용 신규 후보는 유저당 약 14.2~14.3개였으며 fold별 정답 473~498개를 포함했다.
- gate 종료 후 디스크 여유는 `158GB`이다. 원본 요구량 150GB를 간신히 충족하므로 전체 실행 중 추가 대형 파일이 생기지 않도록 감시가 필요하다.

### V13 전체 실행 및 gnoesj 결과 확인 (2026-11-28)

- 우리 V13 전체 실행은 정상 진행 중이다. 외부 로그가 조용한 것은 원본 `run_v13.py`가 단계별 출력을 `DataMining_TeamProject_v13/outputs/V13/logs/`로 넘기기 때문이다.
- 11월 28일 00:18 기준 `build_rest`에서 P용 fold `o21` 저장까지 완료했다. 남은 `o22`, `o23`, test 생성 후 local, final, mix, V3 앙상블 순서로 진행한다.
- 현재 V13 출력은 약 97GB, 디스크 여유는 약 76GB이며 프로세스는 정상 실행 중이다. 남은 예상 시간은 약 7~9시간이다.
- `gnoesj` 최신 원격 커밋은 `635060a`이다. 브랜치 기록상 같은 권영훈 V13 패키지를 GPU 노드에서 실행했으며 gate는 V12 `0.08098` → V13 `0.08085`로 상대 `-0.17%`였지만 `--force`로 완주했다.
- 사용자가 확인한 최재성 제출 `1127_0834_gnoesj_V13_ens_v3w1_rrf60.csv`은 리더보드 `0.08601`을 기록했다. 파일명상 V13과 원래 V3를 같은 비중 RRF(k=60)로 결합한 결과다.
- 해당 CSV와 최종 점수는 최신 `gnoesj` 커밋에는 아직 포함되지 않았다. 따라서 세부 파일 대조는 결과 파일을 직접 받거나 후속 커밋이 올라온 뒤 가능하다.
- 최재성 실행은 gate가 낮아도 V3와의 다양성 때문에 앙상블에서 상승했다. 우리 실행은 같은 구조이면서 gate가 `+1.49%`였으므로 완주 가치가 충분하지만, GPU 비결정성과 학습 결과 차이 때문에 동일한 리더보드 점수를 보장하지는 않는다.

### V13 RTX 3060 OOM 및 메모리 절약 수정 (2026-11-28)

- `build_rest`는 709.5분에 정상 완료됐지만 local의 V12 XGBoost 첫 학습에서 GPU OOM으로 중단됐다.
- 오류 당시 이미 사용한 VRAM 외에 `11.6211GB`를 추가 요청했으나 남은 VRAM은 `7.202GB`였다. 시스템 RAM·디스크 오류나 커널 OOM은 아니었다.
- 32개 학습 fold, P fold 16~23, test 파일은 모두 정상 저장되어 재생성하지 않는다.
- `ranker.py::dmat_stream`과 `final13.py::xgb_stream`을 CUDA 배치 기반 `ExtMemQuantileDMatrix`로 변경했다. 한 fold씩 CUDA 텐서로 넘기고 양자화 페이지는 host RAM에 보관한다.
- 행·특징·label·seed·max_bin·XGBoost 파라미터와 후보는 유지했다. 계산 결과가 완전히 비트 단위로 같다고 보장할 수는 없지만 데이터와 학습 설정은 동일하다.
- `cupy-cuda12x==14.2.0`을 설치하고 requirements에 기록했다. 5만 행·104특징·2트리 실제 CUDA 외부 메모리 학습을 통과했으며 `pip check`도 통과했다.
- 실행기는 완성된 build_rest 파일을 감지해 재실행 시 `local`부터 시작하고 필요한 추가 디스크 기준을 35GiB로 낮춘다. 현재 여유는 약 58GB이다.
