"""fold 16개 학습 데이터 (최상윤) — 분할 시드 8~15 새 fold 생성 + 기존 8개 fold를 같은 표본 형식으로 변환.

권영훈 V8(LB 0.08252)의 '학습 fold 16개 + 오답 20% 표본 + 확률 보정'에 실험 14의 FREEDOM feature 3개를 더하기 위한 데이터.
파일: outputs/sean237333_F16_o{o}_{A|B}sub20.pkl
  = 그 fold의 A(또는 B) 유저 중 정답이 후보에 있는 유저의 행, 순위 feature(r_, z_)는 유저의 전체 후보 안에서 계산,
    FREEDOM feature(fr_s·fr_rank·fr_rpct)도 전체 후보에서 계산한 뒤, 정답 행은 모두 + 오답 행은 20% 표본(시드 = 파일 이름 crc32).
새 fold(8~15): FeatureBuilderV3(features.py와 같은 코드·시드)로 만들되 원본 전체 파일은 저장하지 않음 (디스크 절약).
  FREEDOM 임베딩은 실험 14와 같은 방식으로 그 fold 관측 이력 전체로 학습 → outputs/sean237333_V6_exp14/freedom_o{o}.pt
기존 fold(42·1·2·3~7): 이미 있는 Apos·Bpos 파일(순위 feature 포함)에 FREEDOM feature를 붙여 표본.

    python .../sean237333_fold16.py              # 없는 파일만 만듦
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
import sean237333_freedom as FR  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

OLD_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
NEW_FOLDS = tuple(range(8, 16))
ALL_FOLDS = OLD_FOLDS + NEW_FOLDS
NEG_RATE = 0.2


def sub_path(o, side):
    return OUTPUT_DIR / f"sean237333_F16_o{o}_{'AB'[side]}sub20.pkl"


def sample(F, name):
    keep = (F["y"].to_numpy() == 1) | (np.random.default_rng(zlib.crc32(name.encode())).random(len(F)) < NEG_RATE)
    return F[keep].reset_index(drop=True)


def finish(F, emb, o, side):
    """순위 feature 있는 전체 후보 표 F(정답 있는 유저만) → FREEDOM feature → 표본 → 저장."""
    out = sub_path(o, side)
    F = E14.add_feats(F, emb)
    n = len(F)
    F = sample(F, out.stem)
    pd.to_pickle(F, out)
    log(f"  {out.name}: {n:,} → {len(F):,}행 (정답 {int(F['y'].sum()):,})")


def main():
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    graphs = Et = M = None

    for o in ALL_FOLDS:
        if sub_path(o, 0).exists() and sub_path(o, 1).exists():
            continue
        t = time.time()
        if not (E14.EDIR / f"freedom_o{o}.pt").exists() and graphs is None:
            Mm = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
            E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
            graphs, Et = FR.item_graphs(Mm, E_st)
        emb = E14.fold_embed(o, train, graphs, Et)
        if o in OLD_FOLDS:
            for side in (0, 1):
                if sub_path(o, side).exists():
                    continue
                half = R.halves(o, None, A)[side]
                R.load_train_part(half)
                finish(pd.read_pickle(half.with_name(half.stem + "pos.pkl")), emb, o, side)
        else:
            if M is None:
                M = FT.load_M()
            tr, va = split_per_user(train, seed=o)
            b = FT.FeatureBuilderV3(tr, M)
            users = np.sort(va["user_id"].unique())
            for side, us in ((0, users[np.isin(users, A)]), (1, users[~np.isin(users, A)])):
                if sub_path(o, side).exists():
                    continue
                F = FT.label(b.build(us), va)
                F = R.with_pos(FT.add_rank_features(F, R.RANKED)).reset_index(drop=True)
                finish(F, emb, o, side)
                del F
            del b
            torch.cuda.empty_cache()
        log(f"fold {o} 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
