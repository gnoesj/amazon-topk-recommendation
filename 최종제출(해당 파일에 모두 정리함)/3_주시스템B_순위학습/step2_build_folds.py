"""[주 시스템 B = A(V13) 코드 + [V14] 변경, 2단계] fold 파일 만들기 — 담당: kwonyeonghun (권영훈)

    python step2_build_folds.py --stage gate   # 앞쪽 학습 fold (42·1·2) 먼저
    python step2_build_folds.py --stage rest   # 나머지 학습 fold, P용 fold 8개(분할 시드 16~23), test

fold마다: (없으면) FREEDOM·FREEDOM-R 학습 → L3AE-Qwen → 후보 생성기(출처 17 + l3q_100 + frr_50)로 후보·특징 → 순위 특징 3개
  학습 fold : 갈래(v12, v13)마다 A·B 유저 표본 파일 (순위 특징 r_·z_ 포함, 정답 있는 유저만 + 오답 20% 해시 표본)
  fold 42 B : 갈래마다 전체 후보 평가 파일도 저장 (로컬 평가·분위 매핑 기준)
  P fold·test: 두 갈래를 모두 담은 전체 후보 (순위 특징은 읽을 때 갈래별로 계산)
이미 있는 파일은 건너뛴다 (중간에 끊겨도 다시 실행하면 이어서 함). fold 하나 ≈ 13분 (FREEDOM 2개 학습 5분 포함).
"""
import argparse
import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as C  # noqa: E402
import features as FT  # noqa: E402
import ranker as R  # noqa: E402
import candidate_sources as V  # noqa: E402
from base_features import log  # noqa: E402
from l3ae_model import L3AE, semantic_matrix  # noqa: E402

from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


def jobs(stage):
    if stage == "gate":
        return [("train", o) for o in C.GATE_FOLDS]
    rest = [o for o in C.TRAIN_FOLDS if o not in C.GATE_FOLDS]
    return [("train", o) for o in rest] + [("p", s) for s in C.P_SUBS] + [("test", None)]


def outputs(kind, o):
    name = "test" if kind == "test" else f"o{o}"
    if kind == "train":
        out = [C.sub_path(o, h, a) for h in "AB" for a in C.ARMS]
        return name, out + ([C.eval_path(a) for a in C.ARMS] if o == C.EVAL_FOLD else [])
    return name, [C.half_path(name, h) for h in "AB"]


def l3_embeddings():
    if C.L3_EMB == "qwen4b":
        from qwen_embedding import load_qwen_embeddings

        return load_qwen_embeddings("4B")
    import gpu_ops as gpu

    return gpu.load_st_embeddings()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gate", "rest"), required=True)
    stage = ap.parse_args().stage
    C.mkdirs()
    t0 = time.time()
    train = load_train()
    tu, A, B = C.users_AB()
    isA = np.zeros(tu.max() + 1, bool)
    isA[A] = True
    M = S_q = None
    for kind, o in jobs(stage):
        name, outs = outputs(kind, o)
        if all(q.exists() for q in outs):
            log(f"{name}: 이미 있음")
            continue
        t = time.time()
        if M is None:
            M = FT.load_M()
            S_q = semantic_matrix(C.LF_L3, E=l3_embeddings())
        hist, va = (train, None) if kind == "test" else split_per_user(train, seed=o)
        p_fr, p_frr = V.ensure_freedom(name, hist)
        p_s = V.ensure_frr_seeds(name, hist)  # [V14]
        l3 = L3AE(hist, S=S_q)
        fU, fI = V.load_emb(p_frr)
        b = V.BuilderV13(hist, M, l3.B, fU, fI, vae_epochs=C.VAE_EPOCHS)
        b.fra = V.FraScore([p_frr, *p_s], b.X)  # [V14]
        fra = b.fra
        users = np.sort(np.concatenate([A, B]))
        F = b.build(users)
        X = b.X
        del b, fU, fI
        gc.collect()
        if va is not None:
            F = FT.label(F, va)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        F["l3q_rank"] = V.score_rank(l3.scores, u, i)[1]
        del l3
        torch.cuda.empty_cache()
        F["frr_rank"] = V.score_rank(V.emb_fn(p_frr, X), u, i)[1]
        F["fra_rank"] = V.score_rank(fra, u, i)[1]  # [V14]
        F["fr_s"], F["fr_rank"] = V.score_rank(V.emb_fn(p_fr, X), u, i)
        torch.cuda.empty_cache()
        src = F["src"].to_numpy().astype(np.uint32)
        frr_only = ~V.arm_mask(src, "v12")
        l3_new = ((src & ~V.NEWBIT_L3 & ~V.NEWBIT_FRR) == 0) & ((src & V.NEWBIT_L3) != 0)  # V10 출처 밖, L3AE-Qwen이 뽑은 행
        msg = (f"{name}: {len(F):,}행, 유저당 {len(F) / len(users):.0f}개 (V10 출처 밖 L3AE-Qwen {l3_new.sum() / len(users):.1f}개, "
               f"FREEDOM-R 출처로만 {frr_only.sum() / len(users):.1f}개")
        if va is not None:
            y = F["y"].to_numpy() == 1
            msg += f"; 정답: 전체 후보 안 {int(y.sum()):,}, FREEDOM-R 출처로만 {int((frr_only & y).sum()):,}"
        log(msg + f") — 생성 {time.time() - t:.0f}s")
        a_mask = isA[u]
        if kind == "train":
            for h in "AB":
                for arm in C.ARMS:
                    H = F[(a_mask if h == "A" else ~a_mask) & V.arm_mask(src, arm)].reset_index(drop=True)
                    H = FT.add_rank_features(H, R.RANKED)
                    if o == C.EVAL_FOLD and h == "B":
                        pd.to_pickle(H, C.eval_path(arm))
                    pd.to_pickle(V.sampled(H, o), C.sub_path(o, h, arm))
                    del H
                    gc.collect()
        else:
            for h in "AB":
                pd.to_pickle(F[a_mask if h == "A" else ~a_mask].reset_index(drop=True), C.half_path(name, h))
        del F, X
        gc.collect()
        log(f"{name}: 저장 ({time.time() - t:.0f}s) | 누적 {(time.time() - t0) / 60:.0f}분, "
            f"여유 디스크 {shutil.disk_usage(C.OUT).free / 1e9:.0f}GB")
    log(f"끝 ({(time.time() - t0) / 60:.0f}분)")


if __name__ == "__main__":
    main()
