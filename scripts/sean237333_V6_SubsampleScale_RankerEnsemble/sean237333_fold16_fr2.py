"""fold 16개 표본에 두 번째 FREEDOM feature(fr2_*) 붙이기 (최상윤) — V10용. 일반 방법론 (순서 정보 무관).

실험 19에서 채택한 FREEDOM 변형(--var, 예: d128)의 feature 3개(fr2_s·fr2_rank·fr2_rpct)를 fold 16개 표본 파일
(outputs/sean237333_F16_o{o}_{A|B}sub20.pkl)의 행 순서에 맞춰 작은 배열로 저장: outputs/sean237333_F16fr2_{var}_o{o}_{A|B}.npy (행 × 3).
fr2_rpct(후보 안 순위 비율)는 그 유저의 전체 후보 안에서 계산해야 하므로 —
  기존 fold(42·1·2·3~7): 이미 있는 Apos·Bpos(정답 있는 유저의 전체 후보)에서 계산 후 표본 행만 고름
  새 fold(8~15): FeatureBuilderV3로 후보를 다시 만들어 계산 (sean237333_fold16.py와 같은 코드·시드, 후보 행 키가 같아야 함 → 검사)
FREEDOM 변형 임베딩: 실험 19와 같은 방식(그 fold 관측 이력 전체, 90 에폭, 시드 고정) — outputs/sean237333_V6_exp19/emb_{var}/.
test용: 전체 train으로 같은 방식 학습 → outputs/sean237333_V6_exp19/emb_{var}/freedom_test.pt

    python .../sean237333_fold16_fr2.py --var d128
"""
import argparse
import sys
import time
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
import sean237333_exp19_frvar as X19  # noqa: E402
import sean237333_freedom as FR  # noqa: E402
import sean237333_freedom_v2 as V2  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, OLD_FOLDS, sub_path  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


def fr2_path(var, o, side):
    return OUTPUT_DIR / f"sean237333_F16fr2_{var}_o{o}_{'AB'[side]}.npy"


def key(F):
    return F["user_id"].to_numpy(np.int64) * 100000 + F["item_id"].to_numpy(np.int64)


def attach(full, sub, emb):
    """full(전체 후보, 정답 유저)에 변형 FREEDOM feature 계산 → sub(표본) 행 순서로 (n × 3) 배열."""
    full = full[["user_id", "item_id"]]
    k = key(sub)
    miss = ~np.isin(k, key(full))
    if miss.any():   # 후보 재생성(GPU 학습 비결정성)으로 표본 행 일부가 빠지면 그 행을 더해서 계산 — 비율을 기록
        log(f"    표본 행 중 재생성 후보에 없는 행 {miss.mean() * 100:.3f}% → 더해서 계산")
        full = pd.concat([full, sub.loc[miss, ["user_id", "item_id"]]], ignore_index=True)
    full = E14.add_feats(full.copy(), emb)
    s = pd.DataFrame(full[E14.NEW].to_numpy(np.float32), index=key(full))
    s = s[~s.index.duplicated()]
    return s.loc[k].to_numpy(np.float32)


def test_embed(var, train, M, E_st):
    p = X19.MDIR / f"emb_{var}" / "freedom_test.pt"
    if not p.exists():
        t = time.time()
        cfg_name, seed = X19.SEED_VARS.get(var, (var, 0))
        cfg = V2.VARS[cfg_name]
        FR.P.clear()
        FR.P.update(V2.BASE_P)
        FR.P.update({k: x for k, x in cfg.items() if k in V2.BASE_P})
        V2.Freedom2.ig_layers = cfg.get("ig_layers", 1)
        FR.Freedom = V2.Freedom2
        g, Et = V2.graphs_for(M, E_st, cfg.get("knn", 10), cfg.get("mix", 0.5), {})
        E14.EPOCHS = 90
        U, I = E14.train_freedom(train, {"text+attr": g}, Et, seed=seed)
        seen = train.groupby("user_id")["item_id"].apply(np.array)
        torch.save({"U": U.half().cpu(), "I": I.half().cpu(),
                    "seen_u": np.repeat(seen.index.to_numpy(), seen.str.len()), "seen_i": np.concatenate(seen.to_numpy())}, p)
        FR.P.clear()
        FR.P.update(V2.BASE_P)
        log(f"  [{var}] FREEDOM test(전체 train) 학습 ({time.time() - t:.0f}s)")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", required=True)
    ap.add_argument("--only-old", action="store_true", help="기존 fold 8개만 (새 fold는 후보 재생성이 무거워 따로)")
    args = ap.parse_args()
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    gcache = {}
    test_embed(args.var, train, M, E_st)
    Mb = None
    for o in (OLD_FOLDS if args.only_old else ALL_FOLDS):
        if all(fr2_path(args.var, o, s).exists() for s in (0, 1)):
            continue
        t = time.time()
        emb = X19.var_embed(args.var, o, train, M, E_st, gcache, 90)
        if o in OLD_FOLDS:
            for side in (0, 1):
                half = R.halves(o, None, A)[side]
                full = pd.read_pickle(half.with_name(half.stem + "pos.pkl"))
                sub = pd.read_pickle(sub_path(o, side))
                np.save(fr2_path(args.var, o, side), attach(full, sub, emb))
                del full, sub
        else:
            if Mb is None:
                Mb = FT.load_M()
            tr, va = split_per_user(train, seed=o)
            b = FT.FeatureBuilderV3(tr, Mb)
            users = np.sort(va["user_id"].unique())
            for side, us in ((0, users[np.isin(users, A)]), (1, users[~np.isin(users, A)])):
                sub = pd.read_pickle(sub_path(o, side))
                F = FT.label(b.build(np.unique(sub["user_id"].to_numpy())), va)
                # 재생성 후보가 원래와 같은지 검사: 기존 FREEDOM의 fr_rpct를 다시 계산해 표본 파일 값과 비교
                chk = attach(F, sub, E14.fold_embed(o, train, None, None))[:, 2]
                log(f"    재현 검사 fold {o} {'AB'[side]}: fr_rpct 평균 절대 차이 {np.abs(chk - sub['fr_rpct'].to_numpy()).mean():.5f}")
                np.save(fr2_path(args.var, o, side), attach(F, sub, emb))
                del F, sub
            del b
            torch.cuda.empty_cache()
        log(f"fold {o} 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
