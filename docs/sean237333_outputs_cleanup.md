# outputs/ 정리 목록 — 최상윤 PC (2026-11-25)

> 목적: 권영훈 V13 패키지(`kwonyeonghun` 브랜치 `scripts/V13_FreedomRCandidates/`)를 이 PC에서 돌리기 위한 디스크 확보.
> V13 README 기준 필요한 여유 공간은 **약 150GB**입니다(`outputs/V13/` fold 파일 약 130GB, Qwen3-Embedding-4B 모델 약 8GB, 가상환경).
> **이 문서는 목록만 담고 있습니다. 실제 삭제는 사용자 확인 뒤에 합니다.**

## 현재 상태

| 항목 | 값 |
|---|---|
| C: 여유 공간 | 15.8GB (드라이브는 C: 하나) |
| `outputs/` 전체 | 124.1GB, 항목 413개 |
| 그 밖의 큰 캐시 | pip 캐시 7.2GB, NVIDIA DirectX 셰이더 캐시(`AppData/Local/NVIDIA/DXCache`) 24GB, 다운로드 폴더 23GB(개인 파일, 대상 아님) |

## 그룹별 목록

재생성 경로는 모두 `scripts/sean237333_V6_SubsampleScale_RankerEnsemble/`의 스크립트입니다. 시간은 이 PC 기준 기록에서 가져온 대략값입니다.

### 1순위: 지워도 됨 (완료된 실험의 중간 캐시, V13에서 쓰지 않음) — 107.4GB

| 그룹 | 파일 | 크기 | 쓰던 곳 | 다시 만들려면 |
|---|---|---|---|---|
| A1 기초 fold A/B 표본 | `kwonyeonghun_F9_o{42,1~7}_{A,B}.pkl` 16개 | 41.2GB | V7~V9 학습 원본 (권영훈 V4 코드를 이 PC에서 실행해 만든 것, 권영훈 PC 파일과 무관) | `features.py`·`run_all.py` (fold당 수십 분) |
| A2 기초 fold 정답 유저 행 | `kwonyeonghun_F9_o*_{A,B}pos.pkl` 16개 | 26.9GB | 실험 9~19, fold16·sys3 데이터 | `ranker.py`가 A1에서 자동 생성 |
| A3 기초 test 표본 | `kwonyeonghun_F9_test_{A,B}.pkl` 2개 | 5.0GB | V7~V10 Q 예측 | `features.py --test` |
| B2 fold 16개 표본 (V9) | `sean237333_F16_o*_{A,B}sub20.pkl` 32개 | 11.1GB | 실험 15·17·20~22, V9 | `sean237333_fold16.py` (약 2시간) |
| B3 d128 FREEDOM 점수 | `sean237333_F16fr2_d128_*.npy` 32개 | 0.3GB | 실험 20 (효과 없음) | `sean237333_fold16_fr2.py` |
| C2 V9 최종 Q/P 예측 | `sean237333_V9_xgbF16_mlp160.4/` | 2.5GB | V9 제출 (제출 CSV는 `submissions/`에 있음) | `sean237333_final11.py` |
| C3 V8 최종 Q/P 예측 | `sean237333_V8/` | 2.6GB | V8 제출, V10의 test FREEDOM 임베딩(`freedom_test.pt`) | `sean237333_final10.py` |
| C4 V4 재현·V7 원시 예측 | `kwonyeonghun_V4_*_raw.pkl`, `sean237333_V7_{P*,Q}_raw.pkl` 20개 | 6.1GB | V4 재현, V7 제출 | `ranker.py final`, `sean237333_final9.py` |
| D V6 실험 폴더 | `sean237333_V6_exp*`, `_xgb_*`, `_lgb_raw`, `_cat_A`, `_mlp_A` 20개 | 4.0GB | 실험 3~23 모델·예측 | 각 실험 스크립트 |
| D2 V7 fold 8 랭커 | `sean237333_V7_f8_B/` | 0.02GB | V7 | `sean237333_final9.py` |
| E1 새 후보 행 | `sean237333_FRc_o*.pkl` 8개, `sean237333_FRl_*.pkl` 17개 | 3.8GB | 실험 16, V10 | `sean237333_frcand.py`, `sean237333_sys3_build.py` |
| E2 후보 모델 임베딩 | `sean237333_{masked,frv2,freedom}_*.pt` 48개 | 2.5GB | 실험 12·13·19 후보 평가 | `sean237333_masked.py`, `_freedom.py`, `_freedom_v2.py` |
| E3 B1 평가 캐시 | `sean237333_candB1_*`, `_V6_predB1*`, `_V6_B1_ranks.pkl`, `_V6_diverse_B1.npz` 15개 | 1.3GB | 실험 8~23 평가 | `sean237333_exp8_mlp.py`, `_candeval.py` |
| F V3 원본 랭커 | `V3_raw_r1800_*` 4개 | 0.04GB | V4 재현 확인 | `ranker.py final` |

### 2순위: V10 추가 실험을 다시 할 때만 필요 — 13.8GB

| 그룹 | 파일 | 크기 | 판단 |
|---|---|---|---|
| B1 fold 16개 표본 (V10) | `sean237333_F16x_o*_{A,B}sub20.pkl` 32개 | 13.8GB | 실험 23~25와 V10 학습 데이터입니다. V10 구성으로 더 실험할 계획이 없으면 지워도 됩니다. 다시 만들려면 `sean237333_sys3_build.py`(89분)와 `sean237333_sys3_sub_build.py`(93분)를 실행합니다. 둘 다 A1·A2가 있어야 합니다. |

### 남김 — 2.9GB

| 그룹 | 파일 | 크기 | 이유 |
|---|---|---|---|
| C1 V10 최종 Q/P 예측 | `sean237333_V10_sys3_0.4/` | 2.6GB | 내 최고 LB(0.08466). Q/P 비중 재조정이나 점수 기반 팀 앙상블을 할 때 바로 씀 |
| G 임베딩 | `sean237333_item_qwen3emb_4B.npy`, `gnoesj_item_st_bge-small-en-v1.5.npy`, `gnoesj_meta_arrays.pkl`, `gnoesj_block_rank.npy` | 0.2GB | 만드는 데 시간이 걸리고 크기는 작음 |
| H 로그·요약 CSV·적중 기록 | `sean237333_*.log`, `*.csv`, `sean237333_hits*`, `ordstruct_ci_*` 138개 | 0.03GB | 실험 근거 (로그·CSV는 git의 `results/sean237333_logs/`에도 복사함) |
| I 팀원 제출 참조 | `ref/`, `ref_kwonyeonghun_*.csv` | 0.03GB | 겹침 비교용 |

## 확보 공간 계산

| 단계 | 늘어나는 공간 | 누적 여유 공간 |
|---|---|---|
| 현재 | — | 15.8GB |
| 1순위 삭제 | +107.4GB | 123.2GB |
| 2순위 삭제 | +13.8GB | 137.0GB |
| `pip cache purge` | +7.2GB | 144.2GB |
| NVIDIA DXCache 비우기 (게임·그래픽 셰이더 캐시, 지우면 다음 실행 때 다시 만들어짐) | +24GB | **약 168GB** |

- `outputs/`를 1·2순위까지 지워도 137GB라서 150GB에 모자랍니다. **pip 캐시와 NVIDIA 셰이더 캐시까지 비워야 여유가 생깁니다.**
- V13 본 실행 중에는 `watchdog_95.ps1`로 디스크 95% 감시를 같이 띄웁니다.
- V13 결과를 권영훈에게 보낸 뒤에는 `outputs/V13/`(약 130GB)를 지워도 됩니다(V13 README 5절).
