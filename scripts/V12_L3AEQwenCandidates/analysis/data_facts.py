"""[V12 사전 조사] 데이터 기본 가정 점검 + '같은 날 묶음' 구조 — 담당: kwonyeonghun (권영훈)

(1) 중복 (유저, 상품) 행, test 유저 수, 처음 보는 상품, 이력·정답 수 분포 (fold 42 로컬 분할)
(2) 숨긴 정답 중 '그 유저가 보이는 이력의 다른 상품을 리뷰한 날과 같은 날' 쓴 리뷰의 비율
(3) 그 같은 날 정답을 V10 로컬 혼합(fold 42 B 유저)이 얼마나 후보에 넣고 맞히는가 (묶음 크기별)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import multifold as MF  # noqa: E402

from src.config import K, N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


def main():
    tr = load_train()
    print(f"(1) train {len(tr):,}행, 유저 {tr.user_id.nunique():,}, 상품 {tr.item_id.nunique():,} / 전체 {N_ITEMS:,}")
    print(f"    중복 (유저, 상품) 행: {tr.duplicated(['user_id', 'item_id']).sum()}, test 유저 {len(load_test_users()):,}")
    h, v = split_per_user(tr, seed=42)
    seen = set(zip(h.user_id, h.item_id))
    cnt = np.bincount(h.item_id, minlength=N_ITEMS)
    print(f"    로컬 정답 {len(v):,}개 중 보이는 이력에 이미 있는 것 {sum((a, b) in seen for a, b in zip(v.user_id, v.item_id))}, "
          f"보이는 이력 구매 0회 상품 {int((cnt[v.item_id.to_numpy()] == 0).sum())}")
    print(f"    유저 이력 길이 분위(10/25/50/75/90%): {tr.groupby('user_id').size().quantile([.1, .25, .5, .75, .9]).tolist()}, "
          f"유저당 정답 수 중앙값 {v.groupby('user_id').size().median():.0f}")

    day = lambda df: df.timestamp // 86_400_000  # noqa: E731
    hd = set(zip(h.user_id, day(h)))
    same_all = np.array([(a, b) in hd for a, b in zip(v.user_id, day(v))])
    print(f"(2) 숨긴 정답 중 같은 날 리뷰(그날 보이는 이력 리뷰도 있음): {same_all.mean():.1%}")

    users = np.array(sorted(v.user_id.unique()))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    vB = v[~v.user_id.isin(A)].copy()
    vB["same"] = [(a, b) in hd for a, b in zip(vB.user_id, day(vB))]
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    D10 = OUTPUT_DIR / "V10_local"
    dec = json.loads((D10 / "decision.json").read_text())
    p10, p9 = dict(np.load(D10 / "pred10.npz")), dict(np.load(OUTPUT_DIR / "V9_local" / "pred9.npz"))
    s = MF.blend({k: {"": p9, "F": p10}[dec[k]][k] for k in ("xgb", "cat", "mlp")}, dec["w_cat"], dec["w_mlp"])
    o = np.lexsort((-s, u))
    uo = u[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    r = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    key = lambda a, b: a.astype(np.int64) * 100000 + b  # noqa: E731
    cand, top = set(key(u, i).tolist()), set(key(u[o][r < K], i[o][r < K]).tolist())
    kk = key(vB.user_id.to_numpy(), vB.item_id.to_numpy())
    vB["incand"] = [x in cand for x in kk]
    vB["hit"] = [x in top for x in kk]
    g = vB.groupby("same").agg(n=("hit", "size"), in_cand=("incand", "mean"), hit=("hit", "mean"))
    print("(3) V10 로컬 혼합, fold 42 B 유저 정답 (same = 같은 날 리뷰)\n" + g.to_string())
    vis = pd.Series(1, index=pd.MultiIndex.from_arrays([h.user_id, day(h)])).groupby(level=[0, 1]).size()
    vB["batch"] = [vis.get((a, b), 0) for a, b in zip(vB.user_id, day(vB))]
    print("    그날 보이는 리뷰 수(묶음 크기)별\n" + vB.groupby(pd.cut(vB.batch, [-1, 0, 1, 2, 4, 100]), observed=False)
          .agg(n=("hit", "size"), in_cand=("incand", "mean"), hit=("hit", "mean")).to_string())


if __name__ == "__main__":
    main()
