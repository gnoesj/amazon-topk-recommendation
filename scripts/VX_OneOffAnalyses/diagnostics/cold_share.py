"""검증 정답(B 유저)을 상품의 학습 구매 수로 나눠: 정답 비중, 후보에 든 비율, V6 혼합 top-20 적중률."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "C:/Users/dksdi/dm_work/gnoesj")
sys.stdout.reconfigure(encoding="utf-8")
from src.config import K, SEED
from src.data import load_train
from src.metrics import gt_from_df
from src.split import split_per_user
D = "C:/Users/dksdi/dm_work/gnoesj/outputs/V6_local"
train = load_train()
tr, va = split_per_user(train, seed=SEED)
pop = tr.groupby("item_id").size()
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = set(users.tolist()) - set(A.tolist())
u, i = np.load(f"{D}/ob_ui.npy")
x = (np.load(f"{D}/pred_xgb_s42.npy") + np.load(f"{D}/pred_xgb_s43.npy")) / 2
c = (np.load(f"{D}/pred_cat_s42.npy") + np.load(f"{D}/pred_cat_s43.npy")) / 2
pred = 0.7 * x + 0.3 * c
o = np.lexsort((-pred, u)); uo = u[o]
first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
sel = o[(np.arange(len(uo)) - start) < K]
top = set(zip(u[sel].tolist(), i[sel].tolist()))
cand = set(zip(u.tolist(), i.tolist()))
rows = [(x_, it) for x_ in usB for it in gt[x_]]
g = pd.DataFrame(rows, columns=["u", "i"])
g["pop"] = g["i"].map(pop).fillna(0).astype(int)
g["cand"] = [(a, b) in cand for a, b in zip(g.u, g.i)]
g["hit"] = [(a, b) in top for a, b in zip(g.u, g.i)]
bins = [-1, 0, 4, 9, 19, 49, 99, 10**9]
labels = ["0 (학습에 없음)", "1-4", "5-9", "10-19", "20-49", "50-99", "100+"]
g["b"] = pd.cut(g["pop"], bins=bins, labels=labels)
t = g.groupby("b", observed=False).agg(gt=("i", "size"), cand=("cand", "mean"), hit=("hit", "mean"), hits=("hit", "sum"))
t["gt_share"] = t["gt"] / len(g); t["hit_share"] = t["hits"] / g["hit"].sum()
print(f"B 유저 정답 {len(g):,}개, 적중 {int(g['hit'].sum()):,}개 (정답 기준 적중률 {g['hit'].mean():.4f})")
print(f"상품 수: 학습 구매 1~4회 {(pop <= 4).mean():.1%}, 전체 상품 {len(pop):,}개")
print(f"{'학습 구매 수':14s} {'정답 비중':>8s} {'후보 포함':>8s} {'top20 적중률':>10s} {'적중 비중':>8s}")
for b, r in t.iterrows():
    print(f"{b:14s} {r.gt_share:8.1%} {r.cand:8.1%} {r.hit:10.1%} {r.hit_share:8.1%}")
