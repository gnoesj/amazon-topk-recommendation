# Amazon Top-K Recommendation — 데이터마이닝 팀 프로젝트

[[SSU-DataScience] Amazon top-k recommendation](https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation) 대회 팀 저장소입니다.

| 항목 | 내용 |
|---|---|
| 과제 | 유저 36,043명 각각에게 상호작용할 아이템 **Top-20** 추천 (아이템 19,547개, Amazon 의류/신발/쥬얼리) |
| 지표 | **전체 합산 Recall@20** = Σ적중 수 / Σmin(정답 수, 20) — 유저별 평균 아님 |
| 마감 | **2026-12-04 (목) 23:59:59 KST** |
| 제출 | 팀 전체 **하루 5회** (매일 오전 9시 KST 초기화) |
| 리더보드 | **100% public** → 마감 시점 리더보드 점수가 곧 최종 순위. 동점이면 먼저 제출한 팀이 이김 |
| 기준점 | LightGCN baseline (주최 측) LB **0.04187** |

## 최종 제출 코드 (LB 0.08604, 2026-11-28 기준 26팀 중 3위)

최종 제출은 두 2단계 추천 시스템(후보 생성 → 특징 → 랭커)의 추천 순위를 순위 역수 결합(RRF)으로 합친 것입니다. 최종에 쓴 코드만 아래 위치에 모았고, 실험 과정의 다른 버전과 로그는 각자의 개인 브랜치에 있습니다.

| 순서 | 구성 | 위치 | 실행 | 결과 |
|---|---|---|---|---|
| 1 | 주 시스템 (V13: FREEDOM-R 후보 추가판) | `scripts/V13_FreedomRCandidates/` | `python scripts/V13_FreedomRCandidates/run_v13.py` (먼저 `--smoke`로 점검, 자세한 단계는 폴더 README) | `outputs/V13/v13_ranks100.pkl`, 단독 제출 LB 0.08535 |
| 2 | 리뷰 선호 시스템 (v3) | `scripts/zobbo0408_interacted_ranker_v3.py` + `zobbo0408_v3_features.py`·`zobbo0408_v3_models.py`·`zobbo0408_integrated_ranker_v2.py`·`zobbo0408_v9_base/` | `docs/zobbo0408_interacted_ranker_v3.md`의 실행 명령 | 상위 20 제출 CSV, LB 0.08490 |
| 3 | 두 시스템 결합 (RRF, 리뷰 선호 비중 0.9) | `scripts/V13_FreedomRCandidates/ens13_pair.py` | `--runs <주 시스템 실행별 v13_ranks100.pkl> --v3 <리뷰 선호 시스템 CSV> --w3 0.9` | 최종 제출 CSV, LB 0.08604 |

- 최종 제출에는 주 시스템을 두 PC에서 따로 실행한 결과 두 개를 넣었습니다. 실행 하나만 넣으면 `ens13.py`(또는 `run_v13.py --v3 <CSV>`)와 같은 결과가 나옵니다.
- 최종 입력으로 `ens13_pair.py`를 실행하면 실제 제출 파일(`1128_1001_kwonyeonghun_V13pair_ens_v3w0.9_rrf60.csv`)과 바이트까지 같은 파일이 나오는 것을 확인했습니다.
- 실행 환경은 `scripts/V13_FreedomRCandidates/requirements_v13.txt`를 따르며 GPU가 필요합니다. 주 시스템 전체 실행은 약 13~19시간, 리뷰 선호 시스템은 빈 캐시 기준 약 20~40시간이 걸립니다.

## ⚠️ 반드시 지킬 것

1. **이 저장소는 마감(12/4)까지 private으로 유지합니다.** 대회 규칙상 대회 중 코드를 공개 공유하려면 Kaggle 토론/노트북에서만 해야 합니다.
2. **데이터는 절대 커밋하지 않습니다.** 재배포가 금지되어 있고, `.gitignore`에서 `data/`를 제외해 두었습니다. 각자 Kaggle에서 받으세요.
3. 외부 데이터셋은 사용할 수 없습니다. 특히 **원본 Amazon Reviews를 받아 정답을 찾으면 팀 전체가 0점**입니다.
4. 공개 사전학습 모델(텍스트·이미지 임베딩)로 **제공된 메타데이터에서 특징을 뽑는 것은 허용**됩니다.

## 시작하기

```bash
git clone <저장소 URL>
cd datamining_team
python -m venv .venv
# Windows: .venv\Scripts\activate   /   macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**데이터 준비:** 대회 페이지에서 Join → Rules 동의 → Data 탭에서 Download All을 받은 뒤 아래 위치에 압축을 풉니다.

```
data/ssu-data-science-amazon-top-k-recommendation/
├── train.csv  test.csv  sample_submission.csv
├── item_meta.jsonl  train_reviews.jsonl
```

Kaggle Notebook에서는 `/kaggle/input/...` 경로를 자동으로 찾습니다. 다른 위치에 데이터를 두었다면 환경변수 `DATA_DIR`로 지정하세요.

**동작 확인:**

```bash
python scripts/baseline_popularity.py
# [local] Recall@20 = 0.02272  → submissions/MMDD_HHMM_popularity.csv 생성
```

## 폴더 구조

```
├── src/                     # 팀 공용 코드 (수정 전 단톡방에 공지)
│   ├── config.py            # 경로, N_USERS/N_ITEMS, K=20, SEED=42, VAL_RATIO=0.1
│   ├── data.py              # load_train / load_test_users / load_item_meta / load_reviews / to_csr
│   ├── split.py             # 유저별 10% 홀드아웃 (기본 랜덤, mode="temporal"이면 최근 10%)
│   ├── metrics.py           # 공식 지표 recall_at_k
│   ├── topk.py              # 점수 행렬 → Top-20 (이미 본 아이템 자동 제외)
│   └── submission.py        # 제출 파일 형식 검증 + 저장
├── scripts/                 # 실행 가능한 모델 스크립트 (baseline_popularity.py를 템플릿으로 사용)
│   └── sean237333_probe_split.py  # LB 정답이 랜덤/최근 분할 중 어느 쪽인지 판별 (EXPERIMENTS.md 참고)
├── notebooks/               # 개인 EDA·실험 노트북 (이름_주제.ipynb)
├── submissions/             # 제출 CSV (git 제외)
├── outputs/                 # 임베딩·캐시 등 중간 산출물 (git 제외)
└── EXPERIMENTS.md           # 실험·제출 기록 (팀 공용)
```

## 새 모델 추가하는 법

`scripts/baseline_popularity.py`를 복사한 뒤 `make_score_fn(train_df)`만 바꾸면 됩니다. 이 함수는 `score_fn(user_ids) -> (유저 수, 19547) 점수 배열`을 반환해야 합니다. 그러면 다음은 자동으로 처리됩니다.

- 같은 검증 분할(SEED=42)로 로컬 점수 계산 → 팀원 간 점수 비교 가능
- train에 이미 있는 아이템 제외
- 제출 파일 형식 검증 (유저 누락, 20개, 중복 체크)

## 데이터 메모

- `timestamp`는 **밀리초** 단위입니다.
- rating 1~5 모두 상호작용입니다. 정답은 "리뷰를 남긴 아이템"이므로 **저평점을 지우지 마세요**.
- 유저의 정답 아이템은 그 유저의 train에 절대 없습니다. 그래서 이미 본 아이템은 반드시 제외해야 합니다 (`topk.py`가 처리).
- `train_reviews.jsonl`은 설명과 달리 **train.csv와 행 순서가 다릅니다**. (user_id, item_id) 쌍은 1:1로 같으므로 **두 키로 merge** 하세요.
- `item_meta.jsonl`의 `details` 안에 `Department`(Women/Men/Girls…)와 `Date First Available`(출시일)이 있습니다. 둘 다 유용한 특징 후보입니다.

## 협업 규칙

AI 어시스턴트도 같은 규칙을 따릅니다 ([AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md)). 명령어는 아래 [브랜치 작업 가이드](#브랜치-작업-가이드)를 참고하세요.

- **브랜치:** 작업은 **자기 개인 브랜치에서** 하고, 끝나면 **각자 main에 merge해서 올립니다** (개인 브랜치는 아래 팀원 표). 다른 사람 브랜치는 건드리지 않습니다.
- **push:** 각자의 환경에서 만든 코드는 **바로 push하지 않습니다. push하라는 지시가 떨어졌을 때만** push합니다.
- **파일 이름:** 새 파일은 앞에 본인 아이디를 붙입니다 (예: `scripts/zobbo0408_ease.py`, `notebooks/sean237333_eda.ipynb`). 노트북은 각자 따로 씁니다.
- **공용 코드:** `src/`를 고칠 때는 단톡방에 먼저 알리고, 한 번에 한 명만 고칩니다.
- **제출:** 5회는 팀 공용입니다. 제출하기 전에 단톡방에 알리고, 제출한 뒤에는 `EXPERIMENTS.md`에 기록합니다.
- **노트북:** 큰 출력(그림·대용량 표)은 지우고 커밋합니다.

## 브랜치 작업 가이드

**처음 한 번**

```bash
git fetch
git switch <내 브랜치>
```

**평소 작업 (내 브랜치에서)**

```bash
git switch <내 브랜치>
git fetch origin
git merge origin/main             # 작업 시작 전에 main 최신 내용 받기
# ... 코드 작성 ...
git add -A
git commit -m "무엇을 했는지 (local R@20 0.0xxx)"
git push                          # push 지시가 있을 때만
```

"no upstream branch" 오류가 나면 처음 한 번만 `git push -u origin <내 브랜치>`로 올립니다.

**main에 올리기 (각자)**

내 브랜치에서 먼저 `git merge origin/main`으로 충돌을 해결해 두면, main에서는 충돌 없이 합쳐집니다.

```bash
git switch main
git pull                                # 최신 main 받기
git merge <내 브랜치>                    # 내 작업 합치기
python scripts/baseline_popularity.py   # 합친 뒤 정상 동작 확인
git push                                # push 지시가 있을 때만
git switch <내 브랜치>                   # 다시 내 브랜치로
```

push가 거절되면 다른 사람이 먼저 main에 올린 것입니다. `git pull --no-rebase` 후 다시 `git push`하세요. 다른 사람이 main에 올린 내용은 "평소 작업"의 `git fetch origin` → `git merge origin/main`으로 내 브랜치에 받습니다.

**충돌이 났을 때**

두 사람이 같은 파일의 같은 줄을 고치면 merge가 멈추고, 파일에 아래 표시가 생깁니다.

```
<<<<<<< HEAD
지금 브랜치 쪽 내용
=======
합치려는 쪽 내용
>>>>>>> origin/zobbo0408
```

1. 남길 내용만 남기고 `<<<<<<<`, `=======`, `>>>>>>>` 표시 줄을 지웁니다.
2. `git add <파일>` → `git commit`으로 merge를 끝냅니다.
3. 해결이 어려우면 `git merge --abort`로 합치기 전 상태로 되돌립니다.

`EXPERIMENTS.md`처럼 여러 명이 표 끝에 줄을 추가해서 생긴 충돌은 양쪽 줄을 모두 남기면 됩니다.

## 팀원

| 이름 | GitHub | 개인 브랜치 | 담당 |
|---|---|---|---|
| 권영훈 | [KwonYeongHun](https://github.com/KwonYeongHun) | `kwonyeonghun` |  |
| 박준영 | [zobbo0408](https://github.com/zobbo0408) | `zobbo0408` |  |
| 최상윤 | [sean237333](https://github.com/sean237333) | `sean237333` |  |
| 최재성 | [gnoesj](https://github.com/gnoesj) | `gnoesj` |  |
