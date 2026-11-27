# 최상윤 (sean237333) 작업 폴더 — V6 ~ V10 (최고 LB 0.08466)

> 11/17~11/22 실험과 제출 파일 코드를 모두 이 폴더에 모았습니다. 진행 과정과 수치 근거는 **[`docs/sean237333_progress.md`](../../docs/sean237333_progress.md)**에 있습니다. 아래 표의 `§`는 그 문서의 절 번호입니다.
> 폴더 이름이 V6인 이유: 권영훈 V4 패키지를 기반으로 V6 분석부터 시작했고, 이후 실험도 같은 코드 위에서 이어 갔습니다. 기반 코드의 원래 설명은 [`README_V4_base.md`](README_V4_base.md)에 있습니다.

## 1. 한눈에 보기

| 버전 | 날짜 | 핵심 변경 | 로컬 R@20 (B1) | LB | 제출 스크립트 |
|---|---|---|---|---|---|
| V6 | 11/17 | 권영훈 V4 재현, 누수 없는 로컬 기준점 (A 유저로만 학습한 랭커) | 0.07830 | — | `sean237333_local.py`, `sean237333_analyze.py` |
| V7 | 11/18 | 랭커 학습 fold 3 → 8개 | 0.08078 (3-fold) | 0.08148 | `sean237333_final9.py` |
| V8 | 11/18 | + FREEDOM 점수 feature + 신경망 혼합 | 0.08309 (3-fold) | 미제출 | `sean237333_final10.py` |
| V9 | 11/18 | fold 16개(오답 20% 표본) + FREEDOM feature + 신경망 0.4 | 0.08455 (3-fold) | 0.08328 | `sean237333_final11.py` |
| **V10** | 11/22 | V9 + L3AE-Qwen 후보 + 추가 feature(rev·life·txt·rcf) + 신경망 재학습 | fold 6개 0.08420 (V9 0.08330, +0.94%) | **0.08466** | `sean237333_final13.py` |

- 로컬 점수는 팀 공용 분할(`split_per_user`, SEED=42)의 B1 유저(9,011명) 기준이고, 학습은 A 유저로만 합니다. 같은 유저끼리 paired bootstrap으로 비교하고, **95% CI 하한 > 0**이면 채택합니다.
- `final12.py`(d128 FREEDOM 판 V10)는 fold 16개에서 효과가 재현되지 않아 제출 파일을 만들지 않았습니다 (§4-35).
- 팀 최고는 권영훈 V12 + 박준영 v3 RRF 앙상블 0.08567입니다. 권영훈 님이 여기에 내 V10을 더해 봤지만 0.08560으로 오르지 않았습니다 (EXPERIMENTS.md 11/22).

## 2. 실험 색인

로그와 요약 CSV는 `results/sean237333_logs/`에 있습니다. 원래 `outputs/`에 저장되던 파일을 같은 이름으로 복사했습니다. 진행 기록에 `outputs/sean237333_*.log`로 적힌 파일은 여기서 찾으면 됩니다.

| 실험 | 내용 | 스크립트 | 로그 | 결과 | § |
|---|---|---|---|---|---|
| 0 | V4 재현 | `sean237333_analyze.py repro` | `repro.log`, `repro_check.log` | 재현 확인 | 4-2 |
| 1-1·1-2 | 정답 순위 분포, 후보 출처 기여 | `sean237333_analyze.py` | `analyze.log` (`analyze_INVALID_leak.log`는 누수로 무효 처리한 첫 분석) | 랭커가 병목 | 4-1 |
| 누수 점검 | fold·feature 누수 자동 점검 | `sean237333_leakcheck.py` | `leakcheck.log` | 통과 | 3 |
| 3 | 출처 feature / 모델 순위 요약 | `sean237333_exp3.py` | `exp3.log`, `exp3_results.csv` | 효과 없음 | 4-3 |
| 5-1 | Hard Negative 2단계 랭커 | `sean237333_exp5.py` | `exp5.log`, `exp5_results.csv` | 효과 없음 | 4-4 |
| 6 | 사용자·상품 교차 feature | `sean237333_exp6.py` | `exp6.log` | 효과 없음 | 4-6 |
| 7 | 이질적 랭커 앙상블 (LightGBM, 순서 feature 제외 XGBoost) | `sean237333_local.py` | `exp7.log` | 효과 없음; 순서 feature 제외 시 −12.0% (보고서용) | 4-5 |
| 8 | 누수 없는 V6 기준점 + MLP | `sean237333_exp8_mlp.py` | `exp8_*.log` | 기준점 0.07921 | 4-9 |
| 분석 | 이력 길이별 실패 원인 | `sean237333_hist_analysis.py` | `hist_analysis.*` | 후보 생성 vs 랭킹 실패 | 4-10 |
| 진단 | 후보 생성 방법별 효율 | `sean237333_cand_diag.py` | `cand_diag.*` | — | 4-12 |
| **9** | **학습 fold 3 → 8개** | `sean237333_exp9_folds.py` | `exp9*.log` | **+1.96%, 채택 → V7** | 4-13 |
| 10 | 랭커 용량 | `sean237333_exp10_capacity.py` | `exp10.log` | 변경 불필요 | 4-16 |
| 11·11b | V8 랭커 결합(XGBoost + CatBoost + MLP) | `sean237333_exp11_v8.py`, `_exp11b_weights.py` | `exp11*.log` | 신경망 혼합 채택 | 4-19 |
| 진단 | 학습 조건 vs 제출 조건 | `sean237333_diag_trainsub.py` | `diag_trainsub.log`, `diag_*.csv` | — | 4-20 |
| 12·13 | FREEDOM / Masked Item Prediction 후보 평가 | `sean237333_freedom.py`, `_masked.py`, `_candeval.py` | `freedom.log`, `masked.log`, `candeval_*.csv` | FREEDOM 유망 | 4-21 |
| **14** | **FREEDOM 점수를 랭커 feature로** | `sean237333_exp14_freedom_feat.py` | `exp14*.log` | **+1.82%, 채택 → V8** | 4-22 |
| **15** | **fold 16개 × FREEDOM** | `sean237333_fold16.py`, `_exp15_f16.py` | `fold16.log`, `exp15.log` | **+1.76%, 채택 → V9** | 4-26 |
| 16 | FREEDOM을 후보 출처로 | `sean237333_frcand.py`, `_exp16_frcand.py` | `frcand.log`, `exp16_n50.log` | +0.74%, 미채택 | 4-28 |
| 17 | V9 구성에서 순서 feature 제외 | `sean237333_exp17_f16_noord.py` | `exp17_noord.log` | FREEDOM 효과 유지 (보고서용) | 4-29 |
| 순서 정보 | 진단 1~4, 구조, 순서 그래프, 실험 18·18b | `sean237333_ordprobe*.py`, `_ordstruct.py`, `_ordgraph.py`, `_exp18_ordfeat.py`, `_exp18b_indep.py` | `ord*.log`, `ord*.csv`, `exp18*.log` | 새 정보 없음, 종료 | 4-31~32 |
| 19·20 | FREEDOM 설정 변형(d128) | `sean237333_freedom_v2.py`, `_exp19_frvar.py`, `_fold16_fr2.py`, `_exp20_f16fr2.py` | `freedom_v2.log`, `exp19_*.log`, `exp20.log` | fold 16개에서 효과 소멸 | 4-33~35 |
| 21 | DCNv2 랭커 | `sean237333_exp21_dcn.py` | `exp21.log` | 효과 없음 | 4-36 |
| 22 | 후보 출처 분석 + d128 FREEDOM 후보 | `sean237333_srcprobe.py`, `_frc16.py`, `_exp22_cand.py` | `srcprobe.*`, `frc16.log`, `exp22_*.log` | 효과 없음 | 4-37 |
| BM3 | BM3 후보 평가 | `sean237333_bm3.py` | `bm3.log`, `candeval_bm3*.csv` | 효과 없음 | 4-38 |
| **23** | **세 번째 시스템: L3AE-Qwen 후보 + 추가 feature** | `sean237333_qwen_emb.py`, `_xfeat.py`, `_sys3_build.py`, `_exp23_sys3.py` | `qwen_emb.log`, `sys3_build.log`, `exp23.log` | fold 6개 +0.74% | 4-40 |
| **24** | **세 번째 시스템 신경망 재학습** | `sean237333_exp24_sys3mlp.py` | `exp24.log` | **+0.94%, 채택 → V10** | 4-41 |
| 25 | V10 + CatBoost | `sean237333_exp25_cat.py` | `exp25.log` | 효과 없음 | 4-44 |
| 26 | 교차 인코더 재정렬(Qwen3-Reranker-0.6B) | `sean237333_exp26_rerank.py` | `exp26.log`, `exp26_bench.log` | 효과 없음 | 4-44 |
| **27·27b** | **팀 앙상블 결합 방식 로컬 검증** (RRF 상위 20/100, k, 점수 평균, 유저별 z, 상위 100 점수만 있을 때) | `sean237333_exp27_fusion.py`, `_exp27b_trunc.py` | `exp27.log`, `exp27b.log` | 로컬 대리 실험에선 상위 100 점수 z 결합 ≥ 상위 100 RRF. **LB에서는 깊은 결합(상위 100 RRF 0.08540, −0.3%)이 반증 → z 결합 철회** | 4-46, 4-47 |
| 도구 | V10 상위 100 내보내기, 상위 100 점수 z 결합 앙상블, v3 원래 순서 정렬, **V13 상위 100 점수 내보내기(노드용)** | `sean237333_v10_top100_export.py`, `sean237333_ens_ztop100.py`, `sean237333_v3_anchor_top100.py`, `sean237333_v13_top100_export.py` | — | V10 재현 100% 일치, V12+v3 z 결합 제출 파일 | 4-46 |

## 3. 파일 구성

| 구분 | 파일 |
|---|---|
| 기반 코드 (권영훈 V4, 그대로 사용) | `ease.py`, `features.py`, `gpu.py`, `ranker.py`, `run_all.py`, `gnoesj_base/`, `analysis/subsample_diag.py`, `results/V4_pipeline.log`, `results/subsample_diag.log`, `README_V4_base.md` |
| 데이터 생성 | `sean237333_fold16.py`, `_fold16_fr2.py`, `_frcand.py`, `_frc16.py`, `_qwen_emb.py`, `_xfeat.py`, `_sys3_build.py`, `_sys3_fill_b.py`, `_sys3_sub_build.py` |
| 후보 모델 | `sean237333_freedom.py`, `_freedom_v2.py`, `_masked.py`, `_bm3.py`, `_candeval.py` |
| 실험 | `sean237333_local.py`, `_exp3.py` ~ `_exp26_rerank.py` |
| 분석·진단 | `sean237333_analyze.py`, `_leakcheck.py`, `_hist_analysis.py`, `_cand_diag.py`, `_diag_trainsub.py`, `_srcprobe.py`, `_ordprobe*.py`, `_ordstruct.py`, `_ordgraph.py` |
| 제출 파일 | `sean237333_final9.py`(V7), `_final10.py`(V8), `_final11.py`(V9), `_final12.py`(미사용), `_final13.py`(V10) |
| 기록 | `results/sean237333_logs/` (로그 67개, 요약 CSV 33개) |

## 4. V10 재현 순서

모든 명령은 저장소 루트에서 실행합니다. 대회 데이터가 `data/` 밖에 있으면 환경 변수 `DATA_DIR`를 지정합니다. 중간 파일은 `outputs/`에 생기고 git에는 들어가지 않습니다. V10까지 다시 만들려면 디스크가 약 100GB 필요합니다.

| 순서 | 명령 | 만드는 것 |
|---|---|---|
| 1 | `run_all.py` (V4 기반 코드; V3 fold가 없으면 `features.py`로 fold 42·1·2·3~7·test 생성) | 기초 fold `kwonyeonghun_F9_*` |
| 2 | `sean237333_exp9_folds.py` → `_exp14_freedom_feat.py` | fold별 FREEDOM 임베딩 (`sean237333_V6_exp14/`) |
| 3 | `sean237333_final10.py` | test FREEDOM 임베딩 (`sean237333_V8/freedom_test.pt`) |
| 4 | `sean237333_fold16.py` → `_exp15_f16.py` | fold 16개 표본, V9 랭커 |
| 5 | `sean237333_qwen_emb.py` | Qwen3-Embedding-4B 상품 임베딩 |
| 6 | `sean237333_sys3_build.py` → `_exp23_sys3.py` → `_exp24_sys3mlp.py` | V10 학습 표본(F16x), XGBoost, 신경망 |
| 7 | `sean237333_sys3_sub_build.py` → `_sys3_fill_b.py` | 제출용 B 유저 표본, P fold 새 후보 |
| 8 | `sean237333_final13.py --wm 0.4` | `submissions/MMDD_HHMM_sean237333_V10_sys3_all_mlpXall0.4_w0.5.csv` |

- 이 순서는 실행 기록에서 정리한 것입니다. 처음부터 한 번에 다시 돌려 확인하지는 않았습니다.
- 각 단계의 설정과 시간은 진행 기록의 해당 절에 있습니다.

## 5. 규칙

- 제공된 5개 파일만 씁니다. 공개 사전학습 모델(bge-small, Qwen3-Embedding-4B, Qwen3-Reranker-0.6B, 모두 Apache 2.0)은 제공 메타데이터에서 feature를 뽑는 데만 씁니다.
- 파일 순서 이웃 정보(Dataset Ordering Artifact)는 교수님 공지로 이번 대회에 한해 허용됐습니다. 채택한 개선(FREEDOM, fold 확대, L3AE-Qwen)은 순서 feature를 뺀 조건에서도 효과를 확인했습니다 (실험 17).
- 데이터, `outputs/`, 제출 CSV는 커밋하지 않습니다.
