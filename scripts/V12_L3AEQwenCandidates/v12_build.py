"""[V12 1단계] 새 후보 출처(L3AE-Qwen4B 상위 100)로 fold 파일 전부 다시 만들기 — 담당: kwonyeonghun (권영훈)

V10과 같은 분할·같은 A/B 유저. outputs/V12/ 에 저장:
  학습 fold 32개 (MF.TRAIN_FOLDS) : o{o}_Asub.pkl, o{o}_Bsub.pkl  (순위 특징 포함, 정답 있는 유저만 + 오답 20% 해시 표본)
  P용 fold 8개 (분할 시드 16~23)   : o{s}_A.pkl, o{s}_B.pkl       (전체 후보, 순위 특징은 읽을 때 계산 — V10과 같음)
  test (전체 train으로 생성)       : test_A.pkl, test_B.pkl
  로컬 평가                        : o42_Beval.pkl (fold 42 B 유저 전체 후보, 순위 특징 포함)
확인 실험(analysis/l3cand_gate.py)이 같은 코드로 만든 fold 42(A·B)와 fold 1·2(A) 파일은 그대로 연결해 씀.
fold 하나 ≈ 10분 (생성기 준비 5분 중 Mult-VAE 4분 + 후보·특징 2.5분 + FREEDOM·L3AE 특징·저장). 이미 있는 파일은 건너뜀.
"""
import gc
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import features as FT  # noqa: E402
import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from freedom_feats import free_ram_gb  # noqa: E402
from gnoesj_features import log  # noqa: E402
from l3ae import L3AE, semantic_matrix  # noqa: E402
from l3cand import LF_QWEN, NEWBIT, BuilderL3, freedom_fn, sampled, score_rank  # noqa: E402
from qwen_emb import load_qwen_embeddings  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

D12, DF, DG = OUTPUT_DIR / "V12", OUTPUT_DIR / "V10_freedom", OUTPUT_DIR / "V12_cand"
P_SUBS = list(range(16, 24))
REUSE = {"o42_Asub.pkl": "o42_A_c100.pkl", "o42_Bsub.pkl": "o42_Bsub_c100.pkl", "o42_Beval.pkl": "o42_Beval_c100.pkl",
         "o1_Asub.pkl": "o1_A_c100.pkl", "o2_Asub.pkl": "o2_A_c100.pkl"}


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main():
    t0 = time.time()
    D12.mkdir(exist_ok=True)
    for dst, src in REUSE.items():
        if not (D12 / dst).exists() and (DG / src).exists():
            link(DG / src, D12 / dst)
            log(f"확인 실험 파일 재사용: {src} → {dst}")
    train = load_train()
    tu = np.sort(load_test_users())
    A = np.random.default_rng(0).choice(tu, len(tu) // 2, replace=False)  # V8~V10과 같은 A 유저
    isA_all = np.zeros(tu.max() + 1, bool)
    isA_all[A] = True
    jobs = [("train", o) for o in MF.TRAIN_FOLDS] + [("p", s) for s in P_SUBS] + [("test", None)]
    M = None
    S_q = None
    for kind, o in jobs:
        name = "test" if kind == "test" else f"o{o}"
        outs = {h: D12 / (f"{name}_{h}sub.pkl" if kind == "train" else f"{name}_{h}.pkl") for h in "AB"}
        todo = [h for h, q in outs.items() if not q.exists()]
        if not todo:
            continue
        t = time.time()
        if M is None:
            M = FT.load_M()
            S_q = semantic_matrix(LF_QWEN, E=load_qwen_embeddings("4B"))
        if kind == "test":
            hist, va = train, None
        else:
            hist, va = split_per_user(train, seed=o)
        users = np.sort(np.concatenate([A if h == "A" else np.setdiff1d(tu, A) for h in todo]))
        l3 = L3AE(hist, S=S_q)
        b = BuilderL3(hist, M, l3.B)
        F = b.build(users)
        X = b.X
        del b
        gc.collect()
        if va is not None:
            F = FT.label(F, va)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        F["l3q_rank"] = score_rank(l3.scores, u, i)[1]
        del l3
        torch.cuda.empty_cache()
        F["fr_s"], F["fr_rank"] = score_rank(freedom_fn(DF / f"emb_{name}.npz", X), u, i)
        torch.cuda.empty_cache()
        new_only = (F["src"].to_numpy().astype(np.uint32) & ~NEWBIT) == 0
        msg = f"{name}: {len(F):,}행, 유저당 {len(F) / len(users):.0f}개 (새 출처로만 {new_only.sum() / len(users):.1f}개"
        if va is not None:
            y = F["y"].to_numpy() == 1
            msg += f", 그 안 정답 {int((new_only & y).sum()):,} / 전체 후보 안 정답 {int(y.sum()):,}"
        log(msg + f") — 생성 {time.time() - t:.0f}s")
        a_mask = isA_all[u]
        for h in todo:
            H = F[a_mask if h == "A" else ~a_mask].reset_index(drop=True)
            if kind == "train":
                H = FT.add_rank_features(H, R.RANKED)
                if o == 42 and h == "B" and not (D12 / "o42_Beval.pkl").exists():
                    pd.to_pickle(H, D12 / "o42_Beval.pkl")
                H = sampled(H, o)
            pd.to_pickle(H, outs[h])
            del H
            gc.collect()
        del F, X
        gc.collect()
        log(f"{name}: 저장 {todo} ({time.time() - t:.0f}s) | 누적 {(time.time() - t0) / 60:.0f}분, "
            f"여유 디스크 {shutil.disk_usage(D12).free / 1e9:.0f}GB, RAM 여유 {free_ram_gb():.1f}GB")
    log(f"끝 ({(time.time() - t0) / 60:.0f}분)")


if __name__ == "__main__":
    main()
