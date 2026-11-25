import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
D6 = "C:/Users/dksdi/dm_work/gnoesj/outputs/V6_local"; D7 = "C:/Users/dksdi/dm_work/gnoesj/outputs/V7_local"
u, i = np.load(f"{D6}/ob_ui.npy")
x = (np.load(f"{D6}/pred_xgb_s42.npy") + np.load(f"{D6}/pred_xgb_s43.npy")) / 2
c = (np.load(f"{D6}/pred_cat_s42.npy") + np.load(f"{D6}/pred_cat_s43.npy")) / 2
m = np.mean([np.load(f"{D7}/pred_mlp_s{s}.npy") for s in (42, 43, 44, 45, 46)], axis=0)
v6 = 0.7 * x + 0.3 * c
def sets(pred):
    o = np.lexsort((-pred, u)); uo = u[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
    sel = o[(np.arange(len(uo)) - start) < 20]
    d = {}
    for a, b in zip(u[sel].tolist(), i[sel].tolist()):
        d.setdefault(a, set()).add(b)
    return d
s6 = sets(v6)
for w in (0.1, 0.2):
    s7 = sets((1 - w) * v6 + w * m)
    print(f"local: V6 vs V6+mlp{w}: changed {np.mean([20 - len(s6[k] & s7[k]) for k in s6]):.2f}/20")
