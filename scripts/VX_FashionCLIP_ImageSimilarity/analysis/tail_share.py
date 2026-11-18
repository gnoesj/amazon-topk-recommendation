"""검증 정답을 상품의 학습 구매 수로 나눠 본다: 정답 비중, 기존 후보에 든 비율, V6 혼합 top-20 적중률.
대상: fold 42 B 유저 (V6 로컬 검증과 같은 유저·후보·예측, outputs/V6_local/ 필요)

    python scripts/VX_FashionCLIP_ImageSimilarity/analysis/tail_share.py
"""
import sys

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from src.config import K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

D = OUTPUT_DIR / "V6_local"
tr, va = split_per_user(load_train(), seed=SEED)
pop = np.bincount(tr["item_id"].to_numpy(), minlength=N_ITEMS)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = set(users.tolist()) - set(A.tolist())
u, i = np.load(D / "ob_ui.npy")
pred = 0.7 * (np.load(D / "pred_xgb_s42.npy") + np.load(D / "pred_xgb_s43.npy")) / 2     + 0.3 * (np.load(D / "pred_cat_s42.npy") + np.load(D / "pred_cat_s43.npy")) / 2
o = np.lexsort((-pred, u))
uo = u[o]
first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
sel = o[(np.arange(len(uo)) - start) < K]
top = set(zip(u[sel].tolist(), i[sel].tolist()))
cand = set(zip(u.tolist(), i.tolist()))
g = pd.DataFrame([(x, it) for x in usB for it in gt[x]], columns=["u", "i"])
g["pop"] = pop[g["i"].to_numpy()]
g["cand"] = [(a, b) in cand for a, b in zip(g.u, g.i)]
g["hit"] = [(a, b) in top for a, b in zip(g.u, g.i)]
g["b"] = pd.cut(g["pop"], bins=[-1, 0, 4, 9, 19, 49, 99, 10**9], labels=["0", "1-4", "5-9", "10-19", "20-49", "50-99", "100+"])
t = g.groupby("b", observed=False).agg(n=("i", "size"), cand=("cand", "mean"), hit=("hit", "mean"), hits=("hit", "sum"))
print(f"B 유저 정답 {len(g):,}개, top-20 적중 {int(g['hit'].sum()):,}개 (Recall {g['hit'].mean():.4f}), 학습 구매 수 최소 {pop[pop > 0].min()}회")
print(f"{'학습 구매 수':10s} {'정답 비중':>8s} {'후보 포함':>8s} {'top20 적중률':>10s} {'적중 비중':>8s}")
for b, r in t.iterrows():
    if r.n:
        print(f"{b:10s} {r.n / len(g):8.1%} {r.cand:8.1%} {r.hit:10.1%} {r.hits / g['hit'].sum():8.1%}")
