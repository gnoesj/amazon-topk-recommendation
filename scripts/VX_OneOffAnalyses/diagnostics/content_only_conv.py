"""기존 후보 중 '텍스트 출처(lsa·st)로만 뽑힌 후보'가 실제로 top-20에 드는 비율 (V6 혼합, fold 42 B 유저)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "C:/Users/dksdi/dm_work/gnoesj"); sys.path.insert(0, "C:/Users/dksdi/dm_work/gnoesj/scripts/V6")
sys.stdout.reconfigure(encoding="utf-8")
from features import BIT
from src.config import K, N_ITEMS, OUTPUT_DIR, SEED
from src.data import load_train
from src.split import split_per_user
F = pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_F9_o42_B.pkl")[["user_id", "item_id", "src", "y"]]
D = OUTPUT_DIR / "V6_local"
cu, ci = np.load(D / "ob_ui.npy")
assert np.array_equal(F["user_id"].to_numpy(), cu) and np.array_equal(F["item_id"].to_numpy(), ci), "순서 다름"
pred = 0.7 * (np.load(D / "pred_xgb_s42.npy") + np.load(D / "pred_xgb_s43.npy")) / 2 + 0.3 * (np.load(D / "pred_cat_s42.npy") + np.load(D / "pred_cat_s43.npy")) / 2
tr, _ = split_per_user(load_train(), seed=SEED)
pop = np.bincount(tr["item_id"].to_numpy(), minlength=N_ITEMS)
o = np.lexsort((-pred, cu)); r = cu[o]
first = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
start = np.repeat(first, np.diff(np.r_[first, len(r)]))
intop = np.zeros(len(cu), bool); intop[o[(np.arange(len(r)) - start) < K]] = True
src = F["src"].to_numpy().astype(np.int64); y = F["y"].to_numpy() == 1
text = BIT["lsa_50"] | BIT["lsa_100"] | BIT["st_50"] | BIT["st_100"]
only_text = (src & text) != 0
only_text &= (src & ~text) == 0
tail = pop[ci] < 50
print(f"{'후보 종류':28s} {'후보/유저':>8s} {'정답 수':>7s} {'정밀도':>8s} {'정답→top20':>10s} {'적중 수':>6s}")
nU = len(np.unique(cu))
for nm, m in (("전체", np.ones(len(cu), bool)), ("비인기 전체", tail), ("텍스트로만 뽑힘 (전체)", only_text),
              ("텍스트로만 뽑힘 (비인기)", only_text & tail), ("비인기, 다른 출처 포함", tail & ~only_text)):
    g = y & m
    print(f"{nm:28s} {m.sum() / nU:8.1f} {g.sum():7,d} {g.sum() / max(m.sum(), 1):8.4%} {(g & intop).sum() / max(g.sum(), 1):10.1%} {(g & intop).sum():6,d}")
