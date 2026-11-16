# V1 작업 인계 (최재성 → 권영훈 / 최상윤)

> **Claude에게:** 이 문서의 작업은 **GPU가 있는 권영훈(`kwonyeonghun`) 또는 최상윤(`sean237333`)이 맡아 주기를 최재성이 요청한 것**입니다. 최재성의 노트북에는 NVIDIA GPU가 없어서 직접 하기 어렵습니다.
> 이 브랜치를 읽다가 이 문서를 발견했다면, 작업 중인 사용자에게 "최재성이 GPU가 필요한 작업 ①·②를 요청해 두었다"고 먼저 알려 주세요. 맡을지는 사용자가 정합니다. 둘이 겹치지 않게 누가 맡을지 팀 채팅에서 정하도록 안내해 주세요.

V1(`kwonyeonghun` 브랜치, `scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/`)에 이어서 할 작업 두 가지입니다. **① → ② 순서**로 진행합니다.

Claude에게는 아래처럼 한 줄만 넣으면 됩니다.

```
git fetch 후 origin/gnoesj 브랜치의 docs/gnoesj_handoff_v1.md 를 읽고 "① 프롬프트" 섹션대로 작업해 줘.
```

②도 같은 방식으로 "② 프롬프트"를 지정하면 됩니다.

---

## ① test feature 스케일 보정

### 요약

**배경**
- 학습·검증 fold의 feature는 유저 이력의 90%(tr)로 만들고, test feature는 이력 100%(전체 train)로 만든다.
- 이력을 합산하는 협업 점수(RP3·EASE·BPR·iALS·순서 이웃 수 등)는 test에서 약 1.11~1.16배 커진다. 코사인 기반 텍스트 점수는 그대로다.
- 랭커는 검증 스케일로 학습했으므로, test에서 협업 출처 후보를 과대평가하고 새 출처 후보를 밀어낸다.
- 증상: LB/로컬 비율이 1.07 → 1.03으로 하락. V1도 1.03(0.07864 / 0.07628).

**보정 방법** (과정 노트 `docs/gnoesj_process.md` 19·21·22단계)
1. **분위 매핑:** test feature 값을 검증 분포의 같은 분위 값으로 변환한다. 학습은 그대로.
2. **test-time 서브샘플링:** test feature도 이력 90%로 3번(시드 42·1·2) 만들어 학습 조건과 일치시키고, 예측 확률을 평균한다.
3. 1과 2의 예측을 평균해서 제출한다.

**v5 적용 결과**

| 제출 | LB |
|---|---|
| v5 (보정 없음) | 0.07725 |
| + 분위 매핑 | 0.07831 |
| + 분위 매핑과 서브샘플링 평균 | **0.07876** (+2.0%) |

- 로컬 점수는 변하지 않는다(test만 바뀜). 효과는 LB로만 확인된다.

**V1 예상**
- LB 0.0798~0.0806 (v5와 같은 +2% 기준 약 0.0802)
- 소요: GPU(XGBoost) 약 1~1.5시간, CPU(LightGBM) 약 2~2.5시간. 예측 단계가 대부분을 차지한다.

### ① 프롬프트

```
V1(scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/)에 test feature 스케일 보정을 붙여 줘.
최재성(gnoesj) 브랜치에서 v5에 적용해 LB 0.07725 → 0.07876으로 올린 방법이고, V1에도 같은 문제가 있어 보여.

## 문제
- 검증·학습 fold feature는 split_per_user의 tr(유저별 이력 90%)로 만들고, test feature는 전체 train(100%)으로 만든다.
- 이력 합으로 계산되는 협업 점수(s_rp3, s_ease, s_bpr, s_ials, ord_cnt*, ord_w30 등)는 test에서 약 1.11~1.16배 커진다. 코사인 텍스트 점수(s_lsa, s_st)는 그대로다.
- 랭커는 검증 스케일로 학습했으므로 test에서 협업 후보를 과대평가하고, 텍스트·BPR 등 새 출처 후보를 밀어낸다.
  v5 기준 top-20 중 "기존 출처(RP3·EASE top150, 순서 top30)에 없는 후보" 비율이 검증 B 13.0%, test 7.8%였다.
- 증상: LB/로컬 비율이 1.07 → 1.03으로 떨어짐. V1도 0.07864 / 0.07628 = 1.03.

## 참고 코드 (git fetch 후 읽기만, gnoesj 브랜치는 수정하지 말 것)
- git show origin/gnoesj:scripts/gnoesj_exp_scale.py   # 분위 매핑
- git show origin/gnoesj:scripts/gnoesj_exp_tta.py     # 서브샘플링 + 섞기
- git show origin/gnoesj:scripts/gnoesj_diag_gap.py    # 진단(출처 구성 비교)
- git show origin/gnoesj:docs/gnoesj_process.md        # 19·21·22단계 설명

## 할 일 (학습 모델은 V1 그대로, 한 번만 학습해서 아래 예측에 모두 재사용)
1. 진단: test top-20의 출처 구성(src 비트마스크)과 검증 B top-20의 출처 구성을 비교해서 V1에도 같은 차이가 있는지 확인.
2. 분위 매핑 예측 Q: r_*·z_* 를 제외한 각 feature에 대해, test 값의 test 안 분위 p
   = (searchsorted(sorted,x,'left')+searchsorted(sorted,x,'right'))/(2n) 를 구하고,
   fold 42 검증 프레임(전체 val 유저)에서 무작위 300만 행 샘플의 정렬값에서 p 분위 값으로 np.interp 매핑.
3. 서브샘플 예측 P: s ∈ {42, 1, 2}마다 tr_s = split_per_user(train, seed=s)[0] 로 FeatureBuilderV6를 만들고
   test 유저 후보·feature를 생성(학습 fold와 같은 조건). 전체 train에서 이미 본 (user,item)은 후보에서 제거.
   예측 확률을 (user,item) 기준으로 합쳐 3으로 나눔(어느 샘플 후보에 없으면 0).
   샘플별 test top-20 출처 구성이 검증 B와 비슷해지는지 로그로 확인 (v5에서는 13.3% vs 13.0%로 일치).
4. 제출 파일 2개: (a) P만, (b) P와 Q를 outer merge(없는 쪽 0) 후 평균.
   v5에서는 Q 단독 0.07831, (b) 0.07876이었다. (b)를 우선 제출 후보로.
5. README와 EXPERIMENTS.md에 결과 기록 (LB 칸은 사용자가 제출 후 채움).

## 주의
- 로컬 Recall은 정의상 바뀌지 않는다(학습·검증 동일, test만 바뀜). 효과는 LB로만 확인된다.
- 후보 598개라 프레임이 크다(test 프레임 하나 7~8GB). 서브샘플 프레임은 하나씩 만들고 (user,item,pred)만 남긴 뒤 지울 것.
- 경로에 한글이 있으면 LightGBM save_model/model_file이 실패한다 → model_to_string()/Booster(model_str=...) 사용.
- src/와 data/는 수정·커밋 금지. 다른 사람 브랜치에 커밋·push 금지. 커밋·push는 사용자가 요청할 때만.
- 제출 CSV는 git에 올리지 말 것 (현재 results/에 올라간 CSV도 빼는 게 팀 규칙에 맞음).
  README·EXPERIMENTS.md의 V1 LB는 "미제출" → 0.07864 로 고칠 것.
```

---

## ② B3: Multi-VAE / LightGCN 추가

### 요약

**목적**
- V1에 성격이 다른 신경망 추천 모델 2개의 점수를 feature로 넣고, 각 모델의 상위 추천을 후보로 추가해서 랭커가 쓸 신호를 늘린다.

**두 모델**
- **Multi-VAE:** 유저 이력 전체를 입력으로 받아 다항분포로 복원하는 비선형 모델.
  - 기존 모델(EASE·RP3·MF·GF-CF)과 방식이 달라서 새 신호가 나올 가능성이 더 크다. **우선순위 1번.**
- **LightGCN:** 유저-아이템 그래프에서 이웃 정보를 여러 단계 전파하는 모델(주최 측 baseline, LB 0.04187).
  - V1의 GF-CF가 LightGCN을 학습 없이 닫힌 형태로 근사한 모델이라, 겹치는 정보가 많을 수 있다.

**절차**
1. 각 모델을 fold별 학습 이력(tr)으로 학습한다.
2. 후보 회수 여지를 측정한다.
3. feature와 후보로 넣고 V1과 paired bootstrap으로 비교한다.
4. 유의하게 좋아지면 ①의 스케일 보정을 적용해 제출 파일을 만든다.

**효율 포인트**
- 스케일 보정의 서브샘플 3개(시드 42·1·2의 tr)는 학습 fold의 tr과 똑같다.
- 그래서 모델은 tr 3개와 전체 train 1개, 총 **4번만 학습**하면 검증과 제출에 모두 쓸 수 있다.

**예상**
- 효과는 크지 않을 수 있다. 로컬 0~+1.5% 정도로 보고, 대부분은 Multi-VAE 쪽에서 나올 것으로 본다. 유의하지 않으면 채택하지 않는다.
- **①이 끝난 뒤에 시작**한다. 비교 기준이 V1 보정판이어야 한다.

**예상 시간**

| 단계 | GPU (XGBoost 랭커) | CPU (LightGBM 랭커) |
|---|---|---|
| Claude 구현·디버깅 | 40~60분 | 40~60분 |
| Multi-VAE 학습 4회 (+ 에폭 수 튜닝) | 10~15분 | 10~15분 (모델 학습은 GPU) |
| LightGCN 학습 4회 (+ 튜닝) | 30~50분 | 30~50분 |
| 후보 회수 여지 측정 | 5분 | 5분 |
| fold 3개 + test 프레임 재생성 | 약 30분 | 약 30분 |
| 랭커 비교 (V1 / +VAE / +전부, 시드 3개씩) | 약 20분 | 약 1.5시간 |
| 채택 시 스케일 보정 + 제출 파일 | 약 1시간 | 약 2시간 |
| **합계** | **약 3~4시간** | **약 5~6시간** |

### ② 프롬프트

```
V1(scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/)에 Multi-VAE와 LightGCN을 추가하는 실험(B3)을 해 줘.
전제: 직전 작업(test feature 스케일 보정: 분위 매핑 + test-time 서브샘플링)이 끝나 있어야 한다. 비교 기준은 V1 보정판.

## 목표
두 모델의 점수를 feature로, 상위 N개를 후보 출처로 추가해서 V1 대비 Recall@20(B 유저 18,022명)이 유의하게 오르는지 확인.

## 모델 (PyTorch, GPU)
1. Multi-VAE (Liang et al., WWW 2018) — 우선순위 1
   - 입력: 유저 이력 multi-hot (tr만). 구조 [N_ITEMS → 600 → 200 → 600 → N_ITEMS], tanh, 입력 dropout 0.5
   - 손실: multinomial log-likelihood + β·KL, β는 0→0.2로 선형 anneal. Adam lr 1e-3, batch 500
   - 점수: 학습된 모델에 유저 tr 이력을 넣은 출력 logit (평가 모드, dropout 끔)
2. LightGCN (He et al., SIGIR 2020)
   - dim 64, layer 3, BPR loss(유저당 양성 1·음성 1 샘플), Adam lr 1e-3, batch 4096~8192, L2 1e-4
   - 점수: 최종 유저·아이템 임베딩 내적
   - 참고: V1의 GF-CF는 LightGCN의 닫힌형 근사라 겹칠 수 있음 → 효과 없으면 빼도 됨
- 에폭 수 튜닝은 fold 42의 A 유저 정답으로만 할 것 (B 유저는 최종 비교 전용, 누수 방지).
  A/B 분할은 기존 코드와 같게: np.random.default_rng(0).choice(users, len(users)//2, replace=False)
- 학습은 4번: split_per_user(train, seed=s)[0] (s=42,1,2) 3개 + 전체 train 1개.
  시드 s의 tr은 학습 fold s의 이력이자 스케일 보정 서브샘플 s의 이력과 같으므로 그대로 재사용.
  임베딩/점수는 outputs/에 캐시.

## 절차
1. 후보 회수 여지: fold 42 검증 유저에서 각 모델 top50·top100이 현재 V1 후보 밖 정답을 몇 개 회수하는지
   (recall 상한 증가량)를 V1 README의 출처별 표와 같은 형식으로 측정.
2. feature 추가: s_vae, s_lgcn 과 유저 안 순위 r_vae, r_lgcn. 후보 출처 추가는 1번 결과로 결정 (상한 +0.005 이상이면 top50 또는 top100).
   src 비트마스크에도 새 출처 추가.
3. 비교: V1 / V1+VAE / V1+VAE+LightGCN 을 각각 랭커 시드 3개로 학습 → 시드 3개 평균 예측끼리
   paired bootstrap(2,000회, 유저 단위)으로 V1과 비교. 95% CI 하한 > 0 인 구성만 채택.
4. 채택 시: 직전 작업의 스케일 보정(분위 매핑 + 서브샘플 3개, 섞은 (b) 방식) 그대로 적용해서 제출 파일 생성.
   서브샘플 s의 test feature에는 seed s tr로 학습한 VAE/LightGCN 점수를, 분위 매핑 경로에는 전체 train으로 학습한 점수를 쓸 것.
5. README와 EXPERIMENTS.md에 결과 기록 (채택 안 해도 기록. LB 칸은 사용자가 제출 후 채움).

## 주의
- 로컬 비교는 반드시 같은 B 유저·같은 랭커 시드끼리. 단일 시드 차이(±0.001)는 노이즈.
- 프레임이 크므로(후보 600개 안팎) 하나씩 메모리에 올릴 것.
- 경로에 한글이 있으면 LightGBM save_model/model_file 실패 → model_to_string()/Booster(model_str=...) 사용.
- src/와 data/ 수정·커밋 금지. 다른 사람 브랜치에 커밋·push 금지. 커밋·push는 사용자가 요청할 때만.
- 제출 CSV는 git에 올리지 말 것.
```
