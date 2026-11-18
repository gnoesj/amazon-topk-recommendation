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
| 11/16 | 권영훈 | kwonyeonghun | EASE, λ=300 (`scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/ease.py`) | 0.04781 | (미제출) | ItemKNN 대비 +41%. 학습 약 25초 |
| 11/16 | 권영훈 | kwonyeonghun | **V1 (2단계 랭커 v6)**: 최재성 v5 + GF-CF·UserKNN feature, 후보 출처 확대(BPR·LSA·st top100, GF-CF·iALS top100, UserKNN·같은 날 top50) → 유저당 후보 330→598, 후보 상한 0.199→0.272. fold 3, 시드 3 평균, lr 0.05 (`scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/`) | 0.07628 (B 유저. 같은 환경의 v5 재현 0.07383, paired +0.00245, CI [+0.0008, +0.0041]) | **0.07864** | `1116_0151_kwonyeonghun_ranker_v6_f3.csv`. 팀 최고(직전 0.07831), 3위. LB ≈ local × 1.03. GF-CF 점수가 중요도 2위 |
| 11/17 | 권영훈 | kwonyeonghun | **V2**: V1 + 리뷰 날짜 근접(d_w1/7/30) + 상품명·소재 속성 일치(a_tag/a_mat), XGBoost lr 0.03, 1800 rounds, 시드 3 (`scripts/V2_DateProximity_TitleAttr_TrainTestMatch/`) — 그대로 적용 | 0.07659 (B 유저, 시드 2 평균. V1 XGB 대비 +0.0009, CI [−0.0004, +0.0023]) | 0.07872 | `1117_0107_kwonyeonghun_V2_plain_raw_f3.csv`. V1 대비 +0.1%: 새 feature의 로컬 이득이 LB에선 거의 안 보임 |
| 11/17 | 권영훈 | kwonyeonghun | V2 — 제출용 feature를 분위 매핑으로 학습(90%) 분포에 맞춤 | (로컬은 위와 동일) | **0.08029** | 팀 최고, 3위. 같은 모델의 그대로 적용 대비 **+2.0%** — 학습·제출 조건 보정 효과. `1117_0107_kwonyeonghun_V2_qmap_raw_f3.csv`. test top-20 새 출처 비율 15.4% → 17.9% (검증 22.4%) |
| 11/17 | 권영훈 | kwonyeonghun | V2 — 보정 강도 1.5 / 2 (제출용 값 = 원래 + 강도 × (분위 매핑 − 원래)) | (로컬 동일) | 0.07984 / 0.07881 | 강도 1(0.08029)이 최적. test top-20 새 출처 22.0% / 25.4%는 과보정 |
| 11/17 | 권영훈 | kwonyeonghun | **V3**: V2 + Mult-VAE(GPU, 200 epochs) 점수·후보(vae_50/100) → 후보 647/유저, 상한 0.284. 제출 2종: 분위 매핑(qmap) / 분위 매핑+교차 적합 서브샘플 평균(mix) (`scripts/V3_MultVAE_QmapSubsampleMix/`) | 0.07742 (B 유저, 시드 2 평균. V2 대비 +0.0008, CI [−0.0001, +0.0018]) | qmap 0.08025 / **mix 0.08060** | 팀 최고, 3위. qmap은 V2 qmap(0.08029)과 같음 → Mult-VAE의 리더보드 효과 ≈ 0. mix는 qmap 대비 +0.44% → 서브샘플 혼합 효과. test top-20 새 출처 qmap 18.3% / mix 11.8% (처음 16.6%로 잘못 계산한 것을 정정) |
| 11/17 | 권영훈 | kwonyeonghun | **V4**: V3 모델 그대로, 제출 단계만 변경 — 서브샘플 3→8개(새 5개는 전체 랭커 시드 3개로 예측), 혼합 비율 w=0.5 / 0.7 (`scripts/V4_SubsampleEnsemble8_MixWeight/`). k=3·w=0.5 재현이 V3 mix와 100% 일치 확인 | (로컬은 V3와 동일) | **w0.5 0.08118** / w0.7 0.08114 | 팀 최고, 2위 (1위 0.08122). V3 mix 대비 +0.72%. `1117_1145_kwonyeonghun_V4_k8_w0.5_raw.csv`, `..._w0.7_raw.csv`. test top-20 새 출처 9.6% / 9.4% (V3 mix 11.8%) |
| 11/17 | 권영훈 | kwonyeonghun | **V5**: V4와 같은 모델·제출 방식, 서브샘플 8→16개(새 8개는 분할 시드 8~15, 전체 랭커 시드 3개), w=0.5 (`scripts/V5_SubsampleEnsemble16/`). Q와 서브샘플 8개는 V4 캐시 재사용(값 일치 확인) | (로컬은 V3와 동일) | 0.08116 | V4 w0.5 대비 −0.00002 → 차이 없음. `1117_1438_kwonyeonghun_V5_k16_w0.5_raw.csv`. V4 w0.5와 유저당 top-20 0.89개 다름(겹침 19.11/20) → 이 정도 변화의 리더보드 구분 한계는 약 ±0.0002(1 표준편차)라 효과 측정 불가. 서브샘플 늘리기 중단. test top-20 새 출처 8.6% (V4 9.6%) |
| 11/17 | 권영훈 | kwonyeonghun | **V6**: V5 제출 방식 + CatBoost 랭커(GPU, 깊이 8 대칭 트리, 유저 절반 2개 × 시드 2개) 혼합. Q·P 각각 XGBoost 0.7 + CatBoost 0.3, 최종 0.5·Q + 0.5·P. CatBoost P는 학습에 안 쓴 서브샘플 13개 (`scripts/V6_XGB_CatBoost_RankerBlend/`) | 0.07785 (B 유저, CatBoost 0.3. XGBoost 시드 2개 평균 0.07720 대비 +0.84%. 비중 교차 선택 +0.00058, CI [−0.0001, +0.0013]. 모델 2개끼리 +0.00080, P=0.043) | **0.08146** | 팀 최고, 이전 1위 점수 0.08122 초과. V5 대비 +0.00030 (+0.37%) → 모델 혼합의 로컬 이득이 리더보드로 이어짐 (feature 추가였던 V2·V3와 다름). `1117_2319_kwonyeonghun_V6_cat0.3_w0.5_raw.csv`. CatBoost 단독 0.07540, XGBoost와 로짓 상관 0.952(시드끼리 0.990). V5와 유저당 0.88개 다름. test top-20 새 출처 8.36% |
| 11/18 | 권영훈 | kwonyeonghun | [실험, 미제출] 비인기 상품(구매 50회 미만) 텍스트 최대 유사도 후보 20개 추가, 랭커·혼합은 V6와 같음 (`scripts/VX_TailTextCandidates/`). 사전 측정: 이미지는 텍스트를 넘는 정보가 거의 없음 (`scripts/VX_FashionCLIP_ImageSimilarity/` 3-5절) | V6 0.07785 → 0.07782 (−0.00003, CI [−0.00106, +0.00099]) | (미제출) | 새 후보 정답 274개 중 39개가 top-20에 들었지만, top-20 자리 12,201개를 차지해 기존 적중을 밀어냄 → 순효과 0 |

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
