# 실험 · 제출 기록 — 최재성 (gnoesj)

> 팀 공용 `EXPERIMENTS.md`와 같은 형식의 최재성 실험 행입니다. 공용 표에 행을 넣으면 팀원들이 각자 브랜치를 main에 머지할 때 같은 자리에서 충돌이 나서, 이 파일로 따로 둡니다.
> 자세한 과정은 [`docs/gnoesj_process.md`](gnoesj_process.md)에 있습니다. Local은 `src/split.py` 기본값(SEED=42, 유저별 10%)의 B 유저 Recall@20입니다.

| 날짜 | 담당 | 실험 / 브랜치 | 모델 · 핵심 설정 | Local R@20 | LB | 비고 |
|---|---|---|---|---|---|---|
| 11/09 | 최재성 | gnoesj | EASE λ=200 (`scripts/gnoesj_ease.py`) | 0.04766 (temporal λ=1000 0.03709) | (미제출) | λ 50~2000 탐색 |
| 11/09 | 최재성 | gnoesj | RP3beta α=0.4 β=0.3 (`scripts/gnoesj_rp3b.py`) | 0.04953 (temporal α=.35 β=.2 0.03750) | (미제출) | 단일 모델 최고, 12초 |
| 11/09 | 최재성 | gnoesj | BPR-MF dim128 reg1e-2 30ep (`scripts/gnoesj_mf.py`) | 0.03743 | (미제출) | PureSVD는 0.0263 |
| 11/09 | 최재성 | gnoesj | **2단계 랭커 v3**: RP3β∪EASE top150 후보 → LightGBM(binary), feature 55개(CF 점수·BPR·브랜드/카테고리 일치·텍스트 임베딩), 3 fold, 시드 3 평균, CLIP 제외 (`scripts/gnoesj_ranker.py`) | 0.06131 (val 절반 유저) | **0.06546** | 첫 제출. LB ≈ local × 1.07 |
| 11/14 | 최재성 | gnoesj | **2단계 랭커 v4**: v3 + Dataset Ordering Artifact(공지 허용) — 파일 순서상 이웃 유저(±1/3/10/30 블록)가 본 아이템 수 feature 5개, 이웃 top30 후보 추가 (`scripts/gnoesj_ranker.py`, 설명 `docs/gnoesj_process.md` 12단계) | 0.07005 (val 절반 유저) | **0.07629** | v3 대비 +16% (LB). 후보 +2.4%, feature +11.5% |
| 11/15 | 최재성 | gnoesj | **v4 + 새 모델 feature + 정규화 강화**: iALS·EASE λ1000·P3·아이템 전이·최근 5개 메타 일치 feature 13개 추가, LightGBM leaves 31·L2 10·ff 0.9 (`scripts/gnoesj_exp_phase3.py`, 과정 노트 14~16단계) | 0.07151 (시드 3개 평균, paired +1.9%, CI [+0.00003, +0.0025]) | **0.07668** | LB +0.6%. 하나씩 넣으면 효과 없고 정규화와 함께일 때만 개선 |
| 11/15 | 최재성 | gnoesj | **2단계 랭커 v5**: 위 구성 + BPR·LSA·st 각 top50 후보 추가 → 유저당 후보 219→330, 후보 recall 상한 0.160→0.200 (`scripts/gnoesj_ranker.py --version v5`, 과정 노트 17단계) | 0.07475 (paired vs v4 +0.0047, CI [+0.0030, +0.0063]) | **0.07725** | LB +0.7%로 로컬 개선(+4.5%)보다 작음. LB/local 비율 1.07 → 1.03 |
| 11/15 | 최재성 | gnoesj | v5, fold 3→5 (과정 노트 18단계) | 0.07496 (paired vs fold3 +0.0002, CI [−0.0010, +0.0015]) | 0.07717 | 노이즈 이내 (LB도 fold3과 −0.00008). fold 3개면 충분 |
| 11/15 | 최재성 | gnoesj | [실험] v5 + 리뷰 텍스트 임베딩 feature 12개 (bge-small, `scripts/gnoesj_exp_review.py`, 과정 노트 20단계) | +0.0002 (paired, 시드 3개, CI [−0.0009, +0.0013]) | (미제출) | 효과 없음, 채택 안 함 |
| 11/15 | 최재성 | gnoesj | **v5 + test feature 스케일 보정**: 학습은 v5 그대로, test feature만 분위 매핑으로 검증 분포에 맞춤 (`scripts/gnoesj_exp_scale.py`, 과정 노트 19·21단계) | v5와 동일 (test만 바뀜) | **0.07831** | test top-20 새 후보 비율 7.95% → 9.66% (검증 13.0%) |
| 11/16 | 최재성 | gnoesj | **v5 + test-time 서브샘플링 (a)**: test feature도 이력 90%로 3번 만들어 예측 평균 (`scripts/gnoesj_exp_tta.py`, 과정 노트 22단계) | v5와 동일 (test만 바뀜) | (미제출) | test top-20 새 후보 비율 13.3% (검증 13.0%와 일치) |
| 11/16 | 최재성 | gnoesj | **(b)**: (a) + 분위 보정 예측 평균 (과정 노트 22단계) | v5와 동일 (test만 바뀜) | **0.07876** | 분위 보정 단독 0.07831 대비 +0.6% |
| 11/27 | 최재성 | gnoesj | 팀 앙상블 상위 100 깊은 결합: V12 상위 100 + v3 상위 100, RRF k=60 (`scripts/gnoesj_ens_top100.py`, 과정 노트 26단계) | — | 0.08540 | 팀 최고 0.08567 대비 −0.3%. 상위 20만 쓰는 권영훈 방식 유지 |
| 11/27 | 최재성 | gnoesj | **V13(학교 GPU 노드 실행) + v3**, RRF k=60, v3 비중 1 (`scripts/gnoesj_v13_node/`, 과정 노트 27단계) | 교차 v13 0.08445 vs v12 0.08370 | **0.08601** | 팀 처음 0.086. 확인 실험 −0.17%였지만 앙상블 짝으로 끝까지 실행 |
| 11/27 | 최재성 | gnoesj | V12·V13 반반 + v3 | — | 0.08579 | V12를 섞으면 하락 |
| 11/28 | 최재성 | gnoesj | V13 노드 1·2차 실행 평균 + v3 (v3 비중 1 / 0.8) | — | 0.08589 / 0.08585 | 분할 시드만 바꾼 실행 평균은 잡음 수준 → 실험 종료 |
