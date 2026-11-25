import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
D = "C:/Users/dksdi/dm_work/gnoesj/outputs/V6_local"
u, i = np.load(f"{D}/ob_ui.npy")
P = {k: np.load(f"{D}/pred_{k}.npy") for k in ("xgb_s42", "xgb_s43", "cat_s42", "cat_s43")}
x = (P["xgb_s42"] + P["xgb_s43"]) / 2
c = (P["cat_s42"] + P["cat_s43"]) / 2
def top(pred):
    o = np.lexsort((-pred, u)); uo = u[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
    sel = o[(np.arange(len(uo)) - start) < 20]
    return dict(zip(*np.unique(u[sel], return_index=True))), u[sel], i[sel]
def sets(pred):
    _, us, it = top(pred)
    d = {}
    for a, b in zip(us.tolist(), it.tolist()):
        d.setdefault(a, set()).add(b)
    return d
sx = sets(x)
for w in (0.3, 0.5):
    sb = sets((1 - w) * x + w * c)
    ch = np.mean([20 - len(sx[k] & sb[k]) for k in sx])
    print(f"local: xgb2 vs blend cat{w}: changed {ch:.2f}/20 per user")
s42, s43 = sets(P["xgb_s42"]), sets(P["xgb_s43"])
print(f"local: xgb s42 vs s43 changed {np.mean([20 - len(s42[k] & s43[k]) for k in s42]):.2f}")
