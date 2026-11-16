"""추가 feature가 랭커 점수를 올리는지 확인 (v6 후보, XGBoost GPU, 같은 B 유저 paired bootstrap).
usage: python -I exp_addon.py <root> <V1 folder name>"""
import sys
import time

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[3] / "scripts" / "V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker"
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import ranker as R  # noqa: E402
from features import fold_path  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

GROUPS = {"속성(상품명·소재)": ["a_tag", "a_mat"], "리뷰 날짜 근접": ["d_w1", "d_w7", "d_w30"],
          "평점 가중 협업": ["s_rp3_rate", "s_ease_rate", "q_rp3_rate"], "출처 합의 수": ["n_src"]}
ALL_NEW = [c for g in GROUPS.values() for c in g]
R.XGB_PARAMS["eta"] = 0.05
cfg = R.CONFIGS["v6"]


def load(seed):
    F = pd.read_pickle(fold_path(seed))
    A2 = pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_A2_s{seed}.pkl")
    assert len(F) == len(A2)
    for c in A2.columns:
        F[c] = A2[c].to_numpy()
    return F


train = load_train()
_, va = split_per_user(train, seed=SEED)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
den = np.array([min(len(gt[u]), K) for u in usB], np.float64)

t = time.time()
F = R.select(load(SEED), cfg)
is_a = np.isin(F["user_id"].to_numpy(), A)
extras = []
for s in (1, 2):
    E = load(s)
    extras.append(R.select(E[np.isin(E["user_id"].to_numpy(), A)], cfg))
trainA = pd.concat([R.with_pos(F[is_a])] + [R.with_pos(E) for E in extras])
FB = F[~is_a].copy()
validB = R.with_pos(FB)
del F, extras
base_feats = [c for c in R.feature_list(trainA, cfg) if c not in ALL_NEW]
print(f"준비 {time.time() - t:.0f}s | 학습 {len(trainA):,}행, 기본 feature {len(base_feats)}개")


def run(name, feats, seed):
    t = time.time()
    dtr = R.make_data("xgb", trainA, feats)
    model, best = R.fit_booster("xgb", dtr, 6000, seed=seed, dvalid=R.make_data("xgb", validB, feats, ref=dtr))
    del dtr
    FB["pred"] = R.predict(model, FB, feats, best)
    rec = R.top_k(FB, "pred")
    hits = np.array([len(set(rec.get(int(u), [])) & gt[u]) for u in usB], np.float64)
    imp = R.importance(model, feats)
    imp = (imp / imp.sum()).reindex([c for c in feats if c in ALL_NEW]).round(4).to_dict()
    print(f"  {name:22s} seed {seed}: Recall@20 {hits.sum() / den.sum():.5f}  best_it {best}  ({time.time() - t:.0f}s)  {imp if imp else ''}")
    return hits


def compare(name, h, h0):
    d = h - h0
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    boots = d[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  >> {name}: {d.sum() / den.sum():+.5f} ({d.sum() / h0.sum() * 100:+.2f}%)  95% CI [{lo:+.5f}, {hi:+.5f}]  P(차이≤0)={(boots <= 0).mean():.3f}")


SEEDS = (42, 43)
print("== 기본 (v6) vs 추가 feature 전부 — 시드 2개 평균끼리 비교")
h_base = np.mean([run("기본 v6", base_feats, s) for s in SEEDS], axis=0)
h_all = np.mean([run("+ 전부", base_feats + ALL_NEW, s) for s in SEEDS], axis=0)
compare("전부 − 기본", h_all, h_base)
print("== 그룹 하나씩 추가")
for g, cols in GROUPS.items():
    h = np.mean([run(f"+ {g}", base_feats + cols, s) for s in SEEDS], axis=0)
    compare(f"{g} − 기본", h, h_base)
np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_v6_addon_all.npy", np.stack([usB, h_all, den]))
