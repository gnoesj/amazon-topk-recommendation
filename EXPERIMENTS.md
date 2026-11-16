# 실험 · 제출 기록

- Local은 `src/split.py` 기본값(SEED=42, 유저별 10%)으로 계산한 Recall@20입니다. 모두 같은 분할을 써야 비교할 수 있습니다.
- 제출은 팀 전체 하루 5회입니다 (오전 9시 KST 초기화). 제출하면 LB 칸을 채워 주세요.
- 리더보드가 100% public이라 LB 점수가 곧 최종 점수입니다. 마감 직전에 몰아서 제출하지 마세요.

| 날짜 | 담당 | 실험 / 브랜치 | 모델 · 핵심 설정 | Local R@20 | LB | 비고 |
|---|---|---|---|---|---|---|
| 10/14 | 주최 측 | — | LightGCN (baseline) | — | 0.04187 | 기준점 |
| 11/09 | — | main | 전체 인기순 (`scripts/baseline_popularity.py`) | 0.02272 | (미제출) | 파이프라인 확인용 |
| 11/09 | 최상윤 | sean237333 | [진단] ItemKNN, α=0.5 (`scripts/sean237333_probe_split.py`) | 0.03387 (temporal 0.02403) | (미제출) | 분할 방식 판별용 |
| 11/09 | 최상윤 | sean237333 | [진단] 시점 인기순, 마지막 구매 ±45일 | 0.01883 (temporal 0.02739) | (미제출) | 분할 방식 판별용 |
| 11/09 | 최상윤 | sean237333 | [진단] 전체 인기순 | 0.02272 (temporal 0.02577) | (미제출) | 판별 기준점 |
| 11/09 | 최재성 | gnoesj | EASE λ=200 (`scripts/gnoesj_ease.py`) | 0.04766 (temporal λ=1000 0.03709) | (미제출) | λ 50~2000 탐색 |
| 11/09 | 최재성 | gnoesj | RP3beta α=0.4 β=0.3 (`scripts/gnoesj_rp3b.py`) | 0.04953 (temporal α=.35 β=.2 0.03750) | (미제출) | 단일 모델 최고, 12초 |
| 11/09 | 최재성 | gnoesj | BPR-MF dim128 reg1e-2 30ep (`scripts/gnoesj_mf.py`) | 0.03743 | (미제출) | PureSVD는 0.0263 |
| 11/09 | 최재성 | gnoesj | **2단계 랭커 v3**: RP3β∪EASE top150 후보 → LightGBM(binary), feature 55개(CF 점수·BPR·브랜드/카테고리 일치·텍스트 임베딩), 3 fold, 시드 3 평균, CLIP 제외 (`scripts/gnoesj_ranker.py`) | 0.06131 (val 절반 유저) | **0.06546** | 첫 제출. LB ≈ local × 1.07 |
| 11/14 | 최재성 | gnoesj | **2단계 랭커 v4**: v3 + Dataset Ordering Artifact(공지 허용) — 파일 순서상 이웃 유저(±1/3/10/30 블록)가 본 아이템 수 feature 5개, 이웃 top30 후보 추가 (`scripts/gnoesj_ranker.py`, 설명 `docs/gnoesj_process.md` 12단계) | 0.07005 (val 절반 유저) | **0.07625** | v3 대비 +16% (LB). 후보 +2.4%, feature +11.5% |
| 11/15 | 최재성 | gnoesj | **v4 + 새 모델 feature + 정규화 강화**: iALS·EASE λ1000·P3·아이템 전이·최근 5개 메타 일치 feature 13개 추가, LightGBM leaves 31·L2 10·ff 0.9 (`scripts/gnoesj_exp_phase3.py`, 과정 노트 14~16단계) | 0.07151 (시드 3개 평균, paired +1.9%, CI [+0.00003, +0.0025]) | **0.07668** | LB +0.6%. 하나씩 넣으면 효과 없고 정규화와 함께일 때만 개선 |
| 11/15 | 최재성 | gnoesj | **2단계 랭커 v5**: 위 구성 + BPR·LSA·st 각 top50 후보 추가 → 유저당 후보 219→330, 후보 recall 상한 0.160→0.200 (`scripts/gnoesj_ranker.py --version v5`, 과정 노트 17단계) | 0.07475 (paired vs v4 +0.0047, CI [+0.0030, +0.0063]) | **0.07725** | LB +0.7%로 로컬 개선(+4.5%)보다 작음. LB/local 비율 1.07 → 1.03 |
| 11/15 | 최재성 | gnoesj | v5, fold 3→5 (과정 노트 18단계) | 0.07496 (paired vs fold3 +0.0002, CI [−0.0010, +0.0015]) | 0.07717 | 노이즈 이내 (LB도 fold3과 −0.00008). fold 3개면 충분 |
| 11/15 | 최재성 | gnoesj | [실험] v5 + 리뷰 텍스트 임베딩 feature 12개 (bge-small, `scripts/gnoesj_exp_review.py`, 과정 노트 20단계) | +0.0002 (paired, 시드 3개, CI [−0.0009, +0.0013]) | (미제출) | 효과 없음, 채택 안 함 |
| 11/15 | 최재성 | gnoesj | **v5 + test feature 스케일 보정**: 학습은 v5 그대로, test feature만 분위 매핑으로 검증 분포에 맞춤 (`scripts/gnoesj_exp_scale.py`, 과정 노트 19·21단계) | v5와 동일 (test만 바뀜) | **0.07831** | test top-20 새 후보 비율 7.95% → 9.66% (검증 13.0%) |
| 11/16 | 최재성 | gnoesj | **v5 + test-time 서브샘플링 (a)**: test feature도 이력 90%로 3번 만들어 예측 평균 (`scripts/gnoesj_exp_tta.py`, 과정 노트 22단계) | v5와 동일 (test만 바뀜) | (미제출) | test top-20 새 후보 비율 13.3% (검증 13.0%와 일치) |
| 11/16 | 최재성 | gnoesj | **(b)**: (a) + 분위 보정 예측 평균 (과정 노트 22단계) | v5와 동일 (test만 바뀜) | **0.07876** | 분위 보정 단독 0.07831 대비 +0.6% |

## 분할 방식 진단 (11/09)

리더보드 정답이 "유저별 랜덤 10%"인지 "유저별 최근 10%"인지에 따라 쓸 검증 분할과 모델 방향이 달라집니다. 두 분할에서 순위가 뒤집히는 모델 쌍으로 판별합니다.

| 모델 | random (기본) | temporal |
|---|---|---|
| 전체 인기순 | 0.02272 | 0.02577 |
| 시점 인기순 (마지막 구매 ±45일) | 0.01883 | 0.02739 |
| ItemKNN (전체 이력) | 0.03387 | 0.02403 |
| **ItemKNN ÷ 시점 인기순** | **1.80** | **0.88** |

**판정 방법:** `probe_itemknn`과 `probe_pop_time_90d`를 제출해서 LB 점수를 비교합니다.
- ItemKNN이 시점 인기순보다 훨씬 높으면(약 1.5배 이상) → 랜덤 분할 → `split_per_user(..., mode="random")` (기본값) 유지
- 비슷하거나 시점 인기순이 높으면 → 최근 분할 → `mode="temporal"`로 검증하고 시간 정보를 적극 활용

**결과:** (제출 후 기록)
