"""세 번째 시스템 데이터 (최상윤) — V9 조건(fold 16개) + L3AE-Qwen 후보 + 추가 feature 묶음(sean237333_xfeat). 일반 방법론.

fold마다 (그 fold 관측 이력만 사용):
  1. 기존 후보: 기존 fold(42·1·2·3~7)는 원본 절반 파일, 새 fold(8~15)는 FeatureBuilderV3로 재생성 (실험 20에서 재현 검사 통과)
  2. 새 후보: L3AE-Qwen(λ=500, γ=300, λF=3) 상위 100 중 기존 후보 밖 (비트 BIT_L3), feature는 같은 FeatureBuilderV3로 계산
  3. 학습 표본 outputs/sean237333_F16x_o{o}_Asub20.pkl: A 정답 유저의 (기존 + 새 후보), 순위 feature(r_, z_)·기존 FREEDOM feature·
     추가 feature 묶음(l3q·rev·life·txt·rcf)을 합친 후보 안에서 계산, 정답 전부 + 오답 20% (시드 = 파일 이름 crc32)
  4. 평가 fold(42·1·2·3·4·5): 새 후보 행 중 B 유저 것만 outputs/sean237333_FRl_o{o}_B.pkl (평가 때 원본 B 절반과 합침)

    python .../sean237333_sys3_build.py
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as FT  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_xfeat as XF  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, NEG_RATE, OLD_FOLDS  # noqa: E402
from sean237333_frc16 import Builder  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

BIT_L3 = 1 << 23
TOPN = 100
EVAL_FOLDS = (42, 1, 2, 3, 4, 5)


def train_path(o):
    return OUTPUT_DIR / f"sean237333_F16x_o{o}_Asub20.pkl"


def new_b_path(o):
    return OUTPUT_DIR / f"sean237333_FRl_o{o}_B.pkl"


def new_targets(cx, ex_u, ex_i, users):
    exist = torch.zeros(len(cx.L), N_ITEMS, dtype=torch.bool)
    exist[torch.from_numpy(ex_u.astype(np.int64)), torch.from_numpy(ex_i.astype(np.int64))] = True
    target = {}
    for a in range(0, len(users), 1024):
        ub = users[a:a + 1024]
        top = torch.topk(cx.l3_scores(ub), TOPN, dim=1).indices.cpu().numpy()
        exb = exist[torch.from_numpy(ub.astype(np.int64))].numpy()
        for j, u in enumerate(ub.tolist()):
            it = top[j]
            keep = ~exb[j, it]
            if keep.any():
                target[u] = (it[keep], np.full(int(keep.sum()), BIT_L3, np.uint32))
    return target


def main() -> None:
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    st = XF.Static()
    log(f"고정 자료 준비 (메타·리뷰·Qwen 의미 행렬) ({time.time() - t0:.0f}s)")
    Mb = FT.load_M()
    for o in ALL_FOLDS:
        if train_path(o).exists() and (o not in EVAL_FOLDS or new_b_path(o).exists()):
            continue
        t = time.time()
        tr, va = split_per_user(train, seed=o)
        users = np.sort(va["user_id"].unique())
        cx = XF.Ctx(tr, st)
        b = Builder(tr, Mb)
        if o in OLD_FOLDS:
            ex = pd.concat([pd.read_pickle(h)[["user_id", "item_id"]] for h in R.halves(o, None, A)], ignore_index=True)
            half = R.halves(o, None, A)[0]
            base_A = pd.read_pickle(half.with_name(half.stem + "pos.pkl"))
            base_A = base_A.drop(columns=[c for c in base_A.columns if c.startswith(("r_", "z_"))])
        else:
            base = FT.label(b.build(users), va)
            ex = base[["user_id", "item_id"]]
            base_A = base[np.isin(base["user_id"].to_numpy(), A)].reset_index(drop=True)
            del base
        target = new_targets(cx, ex["user_id"].to_numpy(), ex["item_id"].to_numpy(), users)
        log(f"  fold {o}: L3AE-Qwen 새 후보 {sum(len(v[0]) for v in target.values()) / len(users):.1f}개/유저 ({time.time() - t:.0f}s)")
        b.target = target
        N = FT.label(b.build(users), va)
        if o in EVAL_FOLDS:
            pd.to_pickle(N[~np.isin(N["user_id"].to_numpy(), A)].reset_index(drop=True), new_b_path(o))
        # 학습 표본 (A 정답 유저)
        pos_u = np.unique(base_A.loc[base_A["y"] == 1, "user_id"].to_numpy())
        base_A = base_A[np.isin(base_A["user_id"].to_numpy(), pos_u)]
        NA = N[np.isin(N["user_id"].to_numpy(), pos_u)]
        F = pd.concat([base_A, NA[base_A.columns.intersection(NA.columns)]], ignore_index=True)
        del base_A, NA, N, ex
        F = FT.add_rank_features(F, R.RANKED)
        F = E14.add_feats(F, E14.fold_embed(o, train, None, None))
        F = XF.add_xfeats(F, cx, BIT_L3)
        n = len(F)
        keep = (F["y"].to_numpy() == 1) | (np.random.default_rng(zlib.crc32(train_path(o).stem.encode())).random(n) < NEG_RATE)
        F = F[keep].reset_index(drop=True)
        pd.to_pickle(F, train_path(o))
        nw = F["l3q_new"].to_numpy() == 1
        log(f"  {train_path(o).name}: {n:,} → {len(F):,}행 (새 후보 {int(nw.sum()):,}행, 정답 {int(F['y'].sum()):,} 중 새 후보 {int(F.loc[nw, 'y'].sum()):,})")
        del F, b, cx
        torch.cuda.empty_cache()
        log(f"fold {o} 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
