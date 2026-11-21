"""세 번째 시스템 제출용 데이터 (최상윤) — 실험 23에서 효과가 확인된 뒤에만 실행. 일반 방법론.

sean237333_sys3_build.py(A 학습 표본 + 평가용 B 새 후보)에 더해:
  1. B 유저 학습 표본 outputs/sean237333_F16x_o{o}_Bsub20.pkl (fold 16개) — 모델 B(P 교차 적합용) 학습
  2. P 서브샘플 fold(42·1·2·3~7)의 A 유저 새 후보 행 outputs/sean237333_FRl_o{o}_A.pkl (B 유저 것은 이미 있음)
  3. test 새 후보 행 outputs/sean237333_FRl_test.pkl (전체 train 관측 이력, 기존 후보 = test 절반 파일)

    python .../sean237333_sys3_sub_build.py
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
from sean237333_sys3_build import BIT_L3, new_b_path, new_targets  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

P_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)


def train_b_path(o):
    return OUTPUT_DIR / f"sean237333_F16x_o{o}_Bsub20.pkl"


def new_a_path(o):
    return OUTPUT_DIR / ("sean237333_FRl_test.pkl" if o is None else f"sean237333_FRl_o{o}_A.pkl")


def main() -> None:
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    st = XF.Static()
    Mb = FT.load_M()
    for o in list(ALL_FOLDS) + [None]:
        need_b = o is not None and not train_b_path(o).exists()
        need_a = (o is None or o in P_FOLDS) and not new_a_path(o).exists()
        if not (need_b or need_a):
            continue
        t = time.time()
        if o is None:
            tr, va, users = train, None, np.sort(test_users)
        else:
            tr, va = split_per_user(train, seed=o)
            users = np.sort(va["user_id"].unique())
        cx = XF.Ctx(tr, st)
        b = Builder(tr, Mb)
        if o is None or o in OLD_FOLDS:
            ex = pd.concat([pd.read_pickle(h)[["user_id", "item_id"]] for h in R.halves(o, None, A)], ignore_index=True)
            base_B = None
            if need_b:
                half = R.halves(o, None, A)[1]
                base_B = pd.read_pickle(half.with_name(half.stem + "pos.pkl"))
                base_B = base_B.drop(columns=[c for c in base_B.columns if c.startswith(("r_", "z_"))])
        else:
            base = FT.label(b.build(users), va)
            ex = base[["user_id", "item_id"]]
            base_B = base[~np.isin(base["user_id"].to_numpy(), A)].reset_index(drop=True)
            del base
        b.target = new_targets(cx, ex["user_id"].to_numpy(), ex["item_id"].to_numpy(), users)
        N = b.build(users)
        if va is not None:
            N = FT.label(N, va)
        if need_a:
            keep = np.ones(len(N), bool) if o is None else np.isin(N["user_id"].to_numpy(), A)
            pd.to_pickle(N[keep].reset_index(drop=True), new_a_path(o))
        if need_b:
            pos_u = np.unique(base_B.loc[base_B["y"] == 1, "user_id"].to_numpy())
            base_B = base_B[np.isin(base_B["user_id"].to_numpy(), pos_u)]
            NB = N[np.isin(N["user_id"].to_numpy(), pos_u)]
            F = pd.concat([base_B, NB[base_B.columns.intersection(NB.columns)]], ignore_index=True)
            del base_B, NB
            F = FT.add_rank_features(F, R.RANKED)
            F = E14.add_feats(F, E14.fold_embed(o, train, None, None))
            F = XF.add_xfeats(F, cx, BIT_L3)
            keep = (F["y"].to_numpy() == 1) | (np.random.default_rng(zlib.crc32(train_b_path(o).stem.encode())).random(len(F)) < NEG_RATE)
            pd.to_pickle(F[keep].reset_index(drop=True), train_b_path(o))
            del F
        del N, b, cx, ex
        torch.cuda.empty_cache()
        log(f"{'test' if o is None else f'fold {o}'} 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
