# Interacted Ranker v3

## 목적

Integrated Ranker v2의 16-fold V8/FREEDOM 구조를 유지하면서 후보 회수율, 리뷰 선호 표현, Ordering Artifact, 랭커 다양성을 동시에 확장한다. 외부 데이터는 사용하지 않는다.

## v2 대비 변경

1. **후보 생성**
   - 기존 RP3β, EASE, BPR, LSA, ST, GF-CF, iALS, UserKNN, same-day, Ordering, Mult-VAE 유지
   - FREEDOM Top-50과 SimpleX Top-50을 실제 신규 후보 출처로 추가
   - LightGCN은 후보와 특징 모두에서 제거

2. **SimpleX 특징**
   - cosine 점수, 사용자 후보 내 순위, 최대값 정규화, 백분위 순위, 후보 출처 표시

3. **리뷰·선호 특징**
   - 4~5점 상품의 verified/helpful 가중 의미 프로필
   - 1~2점 상품의 verified/helpful 가중 지양 프로필
   - 후보와 긍정/부정 프로필 유사도 및 차이
   - 긍정·부정 이력이 없는 사용자의 결측 표시
   - Review-TFIDF를 유지하고 상품 title/description/features 문서와 결합
   - verified purchase 비율, helpful vote 평균
   - 브랜드(store), 카테고리(leaf/cat2), 가격, 평균 평점 선호 일치도

4. **Ordering Artifact**
   - 이전/다음 방향 분리
   - window 1, 3, 5, 10, 30, 100
   - 거리 지수 감쇠
   - 여러 window 반복 등장 횟수, window별 사용자 내 순위
   - 가까운 사용자와의 공통 소비량
   - 교수 공지에 따라 이번 대회에만 사용하는 비일반화 특징임을 보고서에 명시

5. **32-fold 학습**
   - 학습 fold는 `42, 1~15, 24~39`의 총 32개
   - P 예측은 학습에 쓰지 않은 `16~23`의 8개 fold 사용

6. **랭커와 혼합**
   - XGBoost, MLP, DCN-V2는 확장된 v3 특징으로 학습
   - CatBoost는 기존 기본 특징만 사용해 다른 랭커와 오류 다양성을 유지
   - 예측은 한 번만 만들고 4개 랭커의 비중 0%를 포함해 탐색
   - 0.10 간격 전체 탐색 후 최고점 주변을 0.05 간격으로 재탐색
   - 짧은 이력은 DCN-V2 기반 콘텐츠/교차 특징을 강화
   - 긴 이력은 XGBoost/MLP 협업 특징을 강화
   - 좁은 취향은 SimpleX 특징과 DCN-V2 교차를 강화
   - P-fold 예측 분산이 크면 최종 Q/P 혼합에서 P 비중을 높임

7. **제출 정책**
   - 로컬 점수가 이전 최고보다 낮아도 `--mode all` 또는 `--mode final`이면 CSV를 생성한다.

## 실행

```bash
OPENBLAS_NUM_THREADS=1 python -u scripts/zobbo0408_interacted_ranker_v3.py \
  --mode all \
  --blend-step 0.05 \
  --simplex-epochs 40 \
  --dcn-epochs 6 \
  --user-chunk 1000 \
  --seeds 42 43 44 \
  --submission-name zobbo0408_interacted_ranker_v3 \
  2>&1 | tee outputs/feature5_logs/49_interacted_ranker_v3.log
```

예상 시간은 빈 캐시 기준 약 20~40시간이다. 32개 fold마다 SimpleX와 확장 특징을 만들고 4개 랭커를 학습하기 때문에 v2보다 오래 걸린다. 중간 캐시가 남아 재실행 시 완료된 fold는 건너뛴다.

## 메모리 절약 실행

- 첫 실행은 Ordering 특징 열을 약 1,227만 후보 행에 한꺼번에 붙이면서 Python 사용량이 약 29.8GB까지 올라가 커널 OOM으로 종료됐다.
- 샘플 준비, 로컬 검증, Q 예측, P 예측을 기본 1,000명 단위로 나눠 처리한다.
- Ordering 점수도 매 조각의 사용자에 대해서만 계산하고, 리뷰 특징은 오답 80%를 제거한 뒤 계산한다.
- 한 사용자의 후보는 항상 같은 조각에 있으므로 사용자 내 순위와 Recall@20 계산 의미는 유지된다.
- `--user-chunk 500`은 더 안전하지만 느리고, `--user-chunk 1500` 이상은 빠르지만 31GB RAM 환경에서는 권장하지 않는다.

## 최종 실험 결과

- 로컬 Recall@20: **0.08575**
- Kaggle 리더보드 Recall@20: **0.08490**
- 최적 고정 혼합: XGBoost 0.30 + MLP 0.55 + DCN-V2 0.10 + CatBoost 0.05
- 사용자별 동적 혼합: 0.08557로 고정 혼합보다 낮아 미채택
- 제출 파일: `1120_1839_zobbo0408_interacted_ranker_v3.csv`
- v2 리더보드 0.08342 대비 절대 +0.00148 개선

