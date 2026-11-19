# Integrated Ranker v2 기반 코드 출처

- 원본: `origin/sean237333` 커밋 `af7edf5`
- 원본 디렉터리: `scripts/sean237333_V6_SubsampleScale_RankerEnsemble`
- 검증 결과: V9 리더보드 Recall@20 `0.08328`

이 디렉터리는 팀에서 검증된 V9의 FREEDOM, XGBoost, MLP 구현을 재사용하기 위한 읽기 가능한 기반 코드다.  
`scripts/zobbo0408_integrated_ranker_v2.py`가 이를 호출하며, 다음 부분은 zobbo0408 통합 코드에서 새로 구성했다.

- 16개 fold를 전체 pickle로 남기지 않고 A/B 절반별 표본 파일만 저장
- FREEDOM 임베딩과 학습 표본의 단계별 캐시·재시작
- B1 3-fold 로컬 Recall@20 평가
- full-history Q와 8개 cross-fit P를 순차 생성해 메모리 사용 제한
- 최종 제출 CSV 자동 검증 및 실행 메타데이터 기록

외부 Amazon 데이터는 사용하지 않으며, 대회에서 제공한 interaction·리뷰·상품 메타데이터와 팀의 기존 텍스트 임베딩 캐시만 사용한다.
