"""후보 목록 재정렬기(24단계) 데이터 내보내기 — 담당: gnoesj (최재성)

v5 fold 캐시(outputs/gnoesj_F_s{42,1,2}_c150_v5.pkl)에서 재정렬기 학습·평가용 배열을 만든다.
  - 학습: fold 42·1·2의 A 유저 중 정답이 후보에 있는 유저 (LightGBM 랭커와 같은 학습 데이터)
  - 평가: fold 42의 B 유저 전부 (18,022명, gnoesj_ranker.py와 같은 평가 대상)
  - feature는 sign·log1p 변환 후 학습 데이터 평균·표준편차로 표준화, float16 저장
  - 비교 기준: 같은 데이터로 학습한 LightGBM(v5, A3 설정, 시드 42)의 B 예측도 함께 저장
GPU 환경으로 옮길 파일은 outputs/gnoesj_lr_train.npz, gnoesj_lr_valid.npz, gnoesj_lr_meta.json 세 개다.

    python scripts/gnoesj_listrank_export.py
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import gnoesj_ranker as R  # noqa: E402
from gnoesj_exp_harness import log, train  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

A3 = dict(num_leaves=31, min_child_samples=300, feature_fraction=0.9, lambda_l2=10.0, learning_rate=0.03)


def tf(X):
    return np.sign(X) * np.log1p(np.abs(X))


def pack(F, feats, mu, sd):
    """user_id로 정렬된 F → (X float16, y int8, item int32, user int32, offsets)."""
    F = F.sort_values("user_id", kind="stable")
    u = F["user_id"].to_numpy(np.int32)
    cut = np.r_[0, np.flatnonzero(np.diff(u)) + 1, len(u)]
    X = ((tf(F[feats].to_numpy(np.float32)) - mu) / sd)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).clip(-8, 8).astype(np.float16)
    return dict(X=X, y=F["y"].to_numpy(np.int8), item=F["item_id"].to_numpy(np.int32), user=u[cut[:-1]],
                off=cut.astype(np.int64))


def main():
    R.VERSION = "v5"
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)

    F = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v5.pkl")
    feats = [c for c in F.columns if c not in R.DROP and "clip" not in c.split("_")]
    is_a = np.isin(F["user_id"].to_numpy(), A)
    FB = F[~is_a].reset_index(drop=True)
    parts = [R.with_pos(F[is_a])]
    del F
    gc.collect()
    for s in (1, 2):
        E = pd.read_pickle(OUTPUT_DIR / f"gnoesj_F_s{s}_c150_v5.pkl")
        E = E[np.isin(E["user_id"].to_numpy(), A)].copy()
        E["user_id"] = E["user_id"].astype(np.int64) + s * 10_000_000  # fold마다 다른 목록으로 구분
        parts.append(E)
        del E
    TR = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    log(f"학습 {len(TR):,}행 / 평가(B) {len(FB):,}행, feature {len(feats)}개")

    # 비교 기준 LightGBM (Bench.run과 같은 방식)
    vB = R.with_pos(FB)
    m = lgb.train({**R.PARAMS, **A3, "seed": 42}, lgb.Dataset(TR[feats], TR["y"]), 5000,
                  valid_sets=[lgb.Dataset(vB[feats], vB["y"])], callbacks=[lgb.early_stopping(200, verbose=False)])
    del vB
    FB["lgb"] = m.predict(FB[feats], num_iteration=m.best_iteration)
    log(f"LightGBM 완료 (best_it={m.best_iteration})")

    sample = TR[feats].sample(min(2_000_000, len(TR)), random_state=0).to_numpy(np.float32)
    Z = tf(sample)
    mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
    del sample, Z

    tr_pack = pack(TR, feats, mu, sd)
    del TR
    gc.collect()
    np.savez(OUTPUT_DIR / "gnoesj_lr_train.npz", **tr_pack)
    log(f"학습 목록 {len(tr_pack['off']) - 1:,}개 저장")
    del tr_pack

    FB = FB.sort_values("user_id", kind="stable")
    va_pack = pack(FB, feats, mu, sd)
    va_pack["lgb"] = FB["lgb"].to_numpy(np.float32)
    va_pack["denom"] = np.array([min(len(gt[u]), K) for u in va_pack["user"]], np.float32)
    np.savez(OUTPUT_DIR / "gnoesj_lr_valid.npz", **va_pack)
    (OUTPUT_DIR / "gnoesj_lr_meta.json").write_text(json.dumps({"feats": feats}, ensure_ascii=False), encoding="utf-8")
    log(f"평가 목록 {len(va_pack['off']) - 1:,}개 저장")


if __name__ == "__main__":
    main()
