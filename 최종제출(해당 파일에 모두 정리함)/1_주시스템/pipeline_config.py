"""[V13] 공통 설정·경로 — 담당: kwonyeonghun (권영훈)

환경 변수 V13_SMOKE=1 이면 스모크 테스트(작은 규모로 전체 흐름만 점검, 약 20분):
  학습 fold 2개, P fold 1개, 유저 A·B 각 300명, FREEDOM 2 에폭, Mult-VAE 3 에폭, L3AE 임베딩은 bge-small(Qwen 내려받기 생략).
  결과는 outputs/V13_smoke/ 에 따로 저장되어 본 실행(outputs/V13/)과 섞이지 않는다.
"""
import os

import numpy as np

import multifold_training as MF

from src.config import OUTPUT_DIR
from src.data import load_test_users

SMOKE = os.environ.get("V13_SMOKE") == "1"
OUT = OUTPUT_DIR / ("V13_smoke" if SMOKE else "V13")
LOGS, EMB, FOLDS = OUT / "logs", OUT / "emb", OUT / "folds"

TRAIN_FOLDS = [42, 1] if SMOKE else list(MF.TRAIN_FOLDS)  # 분할 시드 42·1·2·3~15·24~39 (V9~V12와 같음)
GATE_FOLDS = [42, 1] if SMOKE else [42, 1, 2]
P_SUBS = [16] if SMOKE else list(range(16, 24))
EVAL_FOLD = 42

FR_EPOCHS = 2 if SMOKE else 60    # FREEDOM (V10 설정)
FRR_EPOCHS = 2 if SMOKE else 90   # FREEDOM-R: 상품 그래프 = 2/3·(텍스트·속성) + 1/3·(리뷰 텍스트) (VX_FreedomReviewGraph 설정)
C_REV = 1 / 3
VAE_EPOCHS = 3 if SMOKE else 200
N_L3, N_FRR = 100, 50             # 후보 출처: L3AE-Qwen 상위 100 (V12), FREEDOM-R 상위 50 (V13 새 출처)
L3_EMB = "bge" if SMOKE else "qwen4b"
LF_L3 = 3.0                       # L3AE 텍스트 의미 행렬 λF (V12와 같음; λ=500, γ=300은 l3ae.P_L3)
SMOKE_USERS = 300
GATE_MIN = 0.006                  # 확인 실험 통과 기준: V13 갈래가 V12 갈래보다 +0.6% 이상 (미리 정함)
ARMS = ("v12", "v13")
V12_ONLY_DROP = ("s_frr", "frr_rank")  # V12 갈래는 V12와 같은 특징 102개 (FREEDOM-R 특징 제외)
KEEP_FINAL = 0.4                  # 최종 학습의 추가 오답 표본 (V12와 같음, RAM 32GB 기준)
MLP_SEEDS = (42, 43, 44, 45, 46)
WM_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def users_AB():
    """test 유저 전체, A 유저(V8~V12와 같은 난수), B 유저. 스모크면 앞쪽 300명씩."""
    tu = np.sort(np.asarray(load_test_users()))
    A = np.sort(np.random.default_rng(0).choice(tu, len(tu) // 2, replace=False))
    B = np.setdiff1d(tu, A)
    if SMOKE:
        A, B = A[:SMOKE_USERS], B[:SMOKE_USERS]
    return tu, A, B


def emb_path(kind, name):
    return EMB / f"{kind}_{name}.npz"  # kind: fr (FREEDOM), frr (FREEDOM-R); name: o42, o16, test …


def sub_path(o, h, arm):
    return FOLDS / f"o{o}_{h}sub_{arm}.pkl"


def eval_path(arm):
    return FOLDS / f"o{EVAL_FOLD}_Beval_{arm}.pkl"


def half_path(name, h):
    return FOLDS / f"{name}_{h}.pkl"  # P fold·test: 두 갈래를 모두 담은 전체 후보 (순위 특징은 읽을 때 계산)


def feats_for(all_feats, arm):
    return [c for c in all_feats if not (arm == "v12" and c in V12_ONLY_DROP)]


def mkdirs():
    for d in (OUT, LOGS, EMB, FOLDS):
        d.mkdir(parents=True, exist_ok=True)
