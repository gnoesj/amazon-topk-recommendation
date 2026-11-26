# V13 — V12 + FREEDOM-R(리뷰 텍스트 그래프) 상위 50을 후보 출처로 추가 (권영훈 작성, 최상윤 님 PC에서 실행용)

> **이 폴더 하나로, 대회 데이터만 있으면 처음부터 제출 파일까지 만듭니다.** 이전 버전의 캐시나 다른 파일을 받을 필요가 없습니다.
> 실행 명령은 `run_v13.py` 하나입니다. 먼저 스모크 테스트(약 20분)로 환경을 점검하고, 본 실행(약 17~19시간)을 돌립니다.
> 판정 두 번(확인 실험, 로컬 검증)에서 기준을 못 넘으면 **스스로 멈춥니다.** 쓸모없는 실행에 시간을 쓰지 않으려는 미리 정한 규칙입니다.

**Claude에게 (이 README를 읽고 실행을 돕는 경우):** 1~5절을 순서대로 진행하세요.
- 사용자의 확인 없이 `git push`·커밋을 하지 마세요. 특히 `kwonyeonghun` 브랜치에는 커밋하지 않습니다.
- 대회 데이터나 `outputs/`를 git에 넣지 마세요.
- 실패하면 해당 로그의 마지막 30줄을 보고 6절(문제 해결)을 참고하세요.

---

## 0. 무엇을, 왜

**V12까지의 흐름** (리더보드, 모두 권영훈 `kwonyeonghun` 브랜치)

| 버전 | 바꾼 것 | 리더보드 |
|---|---|---|
| V10 | 후보 647개 + 특징 98개 + FREEDOM 점수 특징 | 0.08382 |
| V12 | + **L3AE-Qwen 상위 100을 후보 출처로** (기존보다 정답 비율 1.43배인 새 후보 유저당 19개) | **0.08490** |
| V12 + 박준영 님 v3, 순위 역수 결합 | 강도가 같고 서로 다른 두 시스템 앙상블 | 0.08567 |
| 같은 결합, v3 비중 0.9 (11/26) | 20위 자리 상품만 바뀜 (V12 README 6-4절) | **0.08569 (팀 최고)** |

**V12가 오른 원리:** 기존 후보보다 정답 비율이 높은 새 후보를, 랭커가 구별할 점수와 함께 넣는 것입니다. 그래도 정답의 약 70%는 아직 후보 밖에 있습니다.

**V13의 근거** (`analysis/next_cand_probe.py`, `results/V13_next_cand_probe.log`; fold 42 B 유저 18,022명)

| 점수 모델 | V12 후보 밖 새 상품 (유저당) | 그 안 정답 | 정밀도 (V12 후보 대비) |
|---|---|---|---|
| **FREEDOM-R 상위 50** | **14.3개** | **245** | **1.32배** |
| FREEDOM 상위 50 (v3가 이미 후보로 씀) | 12.8개 | 194 | 1.16배 |
| L3AE-Qwen 101~200위 / Qwen 텍스트만 상위 50 | 41.1 / 17.7개 | 450 / 173 | 0.84 / 0.75배 (탈락) |

- FREEDOM-R은 FREEDOM(ACM MM 2023)의 상품 그래프에 **리뷰 텍스트 그래프**를 1/3 섞은 것입니다(`scripts/VX_FreedomReviewGraph/`).
- 남은 후보 중 정밀도가 가장 높습니다. 또 **v3에 없는 정보**라서 팀 앙상블의 다양성도 지킵니다.
- 예상 효과 (확인 전 추정):
  - V13 단독: V12 대비 +0.4~0.8% → **0.0852~0.0856**
  - V13 + v3 앙상블: **약 0.0859~0.0861** (현재 팀 최고 0.08569)

## 1. 준비물

| 항목 | 필요 | 비고 |
|---|---|---|
| GPU | NVIDIA CUDA GPU, **16GB 권장** | 최대 사용 약 12GB. CPU만으로는 안 됩니다 |
| RAM | **32GB 이상** | V12 실행 때 32GB PC에서 최고 70~92%. 64GB면 안전 |
| 디스크 여유 | **약 150GB** | fold 파일이 `outputs/V13/`에 약 130GB 생깁니다 |
| OS | Windows 10/11 (권영훈 PC) 또는 Linux | 명령은 Python 하나라 둘 다 됩니다 |
| 인터넷 | Qwen3-Embedding-4B 모델 첫 내려받기 (약 8GB, Hugging Face) | 공개 모델(Apache 2.0). 대회 규칙 4번(공개 사전학습 임베딩으로 제공 메타데이터에서 특징 추출) 허용 |

**저장소를 OneDrive 같은 동기화 폴더 밖에 두세요.** `outputs/`가 크게 늘어나 동기화가 걸립니다. `check_env.py`가 경고합니다.

## 2. 설치

```bash
# (1) 저장소: 이미 clone해 둔 팀 저장소에서. 내 작업 브랜치는 그대로 두고 별도 폴더로 받는 방법(권장)
git fetch origin
git worktree add ../dm_v13 origin/kwonyeonghun      # ../dm_v13 폴더에 권영훈 브랜치 내용 (읽기 전용으로 사용)
cd ../dm_v13
#     또는 새로 받기: git clone https://github.com/KwonYeongHun/DataMining_TeamProject.git dm_v13 && cd dm_v13 && git checkout kwonyeonghun

# (2) 가상환경 (Python 3.12 또는 3.13)
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate

# (3) torch (CUDA 빌드) — GPU에 맞게. RTX 50 시리즈는 cu128, 그 외는 cu121/cu124도 됨
pip install torch --index-url https://download.pytorch.org/whl/cu128

# (4) 나머지
pip install -r scripts/V13_FreedomRCandidates/requirements_v13.txt
```

## 3. 데이터 배치

대회 데이터 5개 파일을 저장소 안 아래 위치에 둡니다. git에는 들어가지 않습니다.
```
data/ssu-data-science-amazon-top-k-recommendation/
    train.csv  test.csv  item_meta.jsonl  train_reviews.jsonl  sample_submission.csv
```
다른 곳에 있으면 환경 변수 `DATA_DIR`에 그 폴더 경로를 넣으면 됩니다(`src/config.py`).
**2절에서 `git worktree`로 받았다면** `data/`는 git에 없어서 새 폴더에 따라오지 않습니다. 원래 저장소의 데이터 폴더를 가리키게 하세요.
```bash
set DATA_DIR=C:\...\원래저장소\data\ssu-data-science-amazon-top-k-recommendation      # Windows cmd
$env:DATA_DIR="C:\...\원래저장소\data\ssu-data-science-amazon-top-k-recommendation"   # PowerShell
export DATA_DIR=/path/to/data/ssu-data-science-amazon-top-k-recommendation           # bash
```

## 4. 실행

모든 명령은 **저장소 루트**(`dm_v13/`)에서, 가상환경을 켠 상태로 실행합니다.

### 4-1. 스모크 테스트 (먼저, 약 20분)
```bash
python scripts/V13_FreedomRCandidates/run_v13.py --smoke
```
- 작은 규모로 모든 단계를 실행합니다. 학습 fold 2개, P fold 1개, 유저 300명씩, FREEDOM 2 에폭이고, Qwen 대신 bge-small을 씁니다.
- 결과는 `outputs/V13_smoke/`에 따로 생깁니다.
- **성공 기준:** 마지막 줄에 `전체 완료`가 나오고 `outputs/V13_smoke/smoke_submission.csv`가 생기면 환경이 정상입니다.
  - 권영훈 PC의 성공 예시가 `results/smoke_example/run_v13_console.txt`에 있습니다. 화면 출력이 이와 같은 순서로 나오면 됩니다.
  - 권영훈 PC는 임베딩 캐시가 있어 7분 걸렸습니다. 새 PC는 임베딩을 만드느라 20분 안팎 걸립니다.
- 스모크의 점수와 판정은 의미가 없습니다. 흐름 점검용입니다.
- 끝나면 `outputs/V13_smoke/` 폴더는 지워도 됩니다.

### 4-2. 본 실행 (약 17~19시간)
```bash
python scripts/V13_FreedomRCandidates/run_v13.py
```
(선택) 다른 창에서 메모리·디스크 95% 감시를 띄울 수 있습니다. 95%를 넘으면 실행을 멈춥니다.
```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/V13_FreedomRCandidates/watchdog_95.ps1
```

| 단계 | 하는 일 | 예상 시간 (RTX 5060 Ti 16GB, RAM 32GB 기준) |
|---|---|---|
| check_env | 패키지·GPU·RAM·디스크·데이터 확인 | 1분 |
| prep_embeddings | 상품·리뷰 bge 임베딩, Qwen3-Embedding-4B 상품 임베딩 | 약 30분 (+ 모델 내려받기) |
| build_gate | 학습 fold 42·1·2 생성 (fold마다 FREEDOM·FREEDOM-R 학습 + 후보·특징) | 약 40분 |
| **gate** | **확인 실험**: 같은 fold 결과의 v12 갈래 vs v13 갈래 (XGBoost, fold 3개). **+0.6% 미만이면 여기서 멈춤** | 약 10분 |
| build_rest | 나머지 학습 fold 29개 + P용 fold 8개 + test | 약 8~9시간 |
| **local** | **로컬 검증**: fold 32개로 두 갈래 각각 XGBoost·신경망 학습, 교차 선택 비교. **v13 ≤ v12면 여기서 멈춤** | 약 1.5시간 |
| final | 최종 학습(64개 파일) + Q·P 예측 | 약 5.5시간 |
| mix | 혼합 → 제출 CSV | 약 3분 |

- 진행 상황은 화면과 `outputs/V13/logs/<단계>.log`에 나옵니다.
- **중간에 끊기면 같은 명령을 다시 실행하세요.** 끝난 파일·모델은 건너뛰고 이어서 합니다. 특정 단계부터 하려면 `--from build_rest`처럼 씁니다.
- 판정에서 멈췄을 때 그래도 끝까지 만들려면 `--force`를 붙입니다. 이 경우 결과를 쓸지는 권영훈과 상의합니다.

### 4-3. (선택) 팀 앙상블: V13 + 박준영 님 v3
v3 제출 파일 `1120_1839_zobbo0408_interacted_ranker_v3.csv`를 권영훈이나 박준영 님께 받아서:
```bash
python scripts/V13_FreedomRCandidates/ens13.py <v3 CSV 경로>        # 같은 비중(기본 1). V12에서는 0.9가 +0.00002로 사실상 같음 (V12 README 6-4절)
```
본 실행에 `--v3 <경로>`를 붙이면 마지막에 이 단계까지 합니다.

## 5. 결과물: 권영훈에게 보내 줄 것

| 파일 | 내용 |
|---|---|
| `submissions/MMDD_HHMM_kwonyeonghun_V13_frrcand_mlp{w}_w0.5.csv` | **V13 단독 제출 파일** |
| `submissions/MMDD_HHMM_kwonyeonghun_V13_ens_v3w1_rrf60.csv` | (4-3을 했다면) V13 + v3 앙상블 |
| `outputs/V13/gate.json`, `outputs/V13/decision.json` | 확인 실험·로컬 검증 결과 |
| `outputs/V13/logs/` 폴더 전체 | 실행 기록 |

- 이 파일들은 git으로 올리지 말고 메신저·드라이브로 직접 보내 주세요. 제출 파일과 로그는 작아서 괜찮습니다.
- 리더보드 제출은 팀 하루 5회 한도 안에서 권영훈과 상의해 정합니다.
- `outputs/V13/`의 큰 fold 파일(약 130GB)은 결과를 보낸 뒤 지워도 됩니다.

## 6. 문제 해결

| 증상 | 원인·해결 |
|---|---|
| `check_env`에서 `[실패] CUDA GPU를 torch가 찾지 못함` | CPU용 torch가 깔림 → 2절 (3)의 CUDA 빌드로 다시 설치 |
| final 단계 중 PC가 매우 느려지거나 감시 스크립트가 종료 | RAM 부족. `v13cfg.py`의 `KEEP_FINAL = 0.4`를 0.3으로 낮추고 `--from final`로 다시 실행. 확률 보정에 자동 반영되어 점수 크기 문제는 없음 |
| `CUDA out of memory` | 다른 GPU 프로그램(게임, 브라우저 하드웨어 가속 등)을 끄고 같은 명령 재실행 |
| prep_embeddings에서 Qwen 내려받기 실패 | 인터넷·Hugging Face 접속 확인 후 재실행 (받은 부분은 캐시됨) |
| pandas DLL 오류 (Windows) | pandas 3.x 문제 → `pip install "pandas<3"` |
| `데이터 파일 … 없음` | 3절 위치 확인, 또는 `DATA_DIR` 환경 변수 지정 |
| 한 단계가 이유 없이 실패 | `outputs/V13/logs/<단계>.log` 마지막 30줄 확인. 같은 명령 재실행으로 이어서 진행 |

## 7. 설계 요약 (코드 구조)

| 파일 | 내용 |
|---|---|
| `run_v13.py` | **실행 진입점** (단계 실행, 판정에서 멈춤, 이어 실행) |
| `v13cfg.py` | 설정·경로. 스모크 모드 규모, 갈래, 판정 기준(+0.6%) |
| `v13cand.py` | 후보 생성기 `BuilderV13`: V10 출처 17개 + l3q_100(L3AE-Qwen) + **frr_50(FREEDOM-R)**. FREEDOM·FREEDOM-R fold별 학습, 해시 표본 |
| `check_env.py`, `prep_embeddings.py` | 환경 점검, 임베딩 캐시 |
| `v13_build.py` | fold 파일. 학습 fold는 갈래(v12 = V12 후보·특징 102개, v13 = 전부·특징 104개)별 표본 |
| `v13_gate.py`, `v13_local.py` | 판정 두 번 (같은 fold 결과에서 두 갈래 비교 → 다른 PC에서도 공정한 비교) |
| `final13.py`, `mix13.py`, `ens13.py` | 최종 학습·예측, 제출 파일, 팀 앙상블 |
| `l3ae.py`, `qwen_emb.py`, `freedom.py`, `review_graph.py` | L3AE(CIKM 2025), Qwen3 임베딩, FREEDOM(ACM MM 2023), 리뷰 그래프 |
| `features.py`, `ranker.py`, `multifold.py`, `nn_ranker.py`, `gpu.py`, `ease.py`, `gnoesj_base/` | V9~V12 공용 코드 (`multifold.py`만 작은 파일 대응 1줄 수정) |
| `analysis/next_cand_probe.py` | 0절 근거 측정 (권영훈 PC의 V12 캐시가 필요해 다른 PC에서는 실행 불필요) |
| `results/` | 근거 측정 로그, 권영훈 PC 스모크 테스트 기록(성공 예시) |
| `watchdog_95.ps1` | RAM·디스크 95% 감시 (Windows) |

**V12와 다른 점**
- 후보 출처가 하나 늘었습니다(FREEDOM-R 상위 50, 유저당 약 14개).
- 특징이 2개 늘었습니다(s_frr, frr_rank).
- CatBoost를 뺐습니다(V12 로컬 결정에서 비중 0).
- 판정 기준을 V12 갈래와의 비교로 바꿨습니다.

나머지(fold 32개, 분위 매핑 Q + 서브샘플 P, 혼합 방식)는 V12와 같습니다.

**아이디어 출처:** FREEDOM 특징은 최상윤 님 V9에서 시작했습니다(V10 README). v3는 박준영 님 작업입니다.
