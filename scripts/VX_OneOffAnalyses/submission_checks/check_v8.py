import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = "C:/Users/dksdi/OneDrive/바탕 화면/Kwon/학교관련/datamining_team"
D = R + "/data/ssu-data-science-amazon-top-k-recommendation"
S = "C:/Users/dksdi/dm_work/gnoesj/submissions"
v5 = pd.read_csv(f"{S}/1118_1852_kwonyeonghun_V8_f16_cat0.3_mlp0.2_w0.5_raw.csv")
ss = pd.read_csv(f"{D}/sample_submission.csv")
tr = pd.read_csv(f"{D}/train.csv")
print("cols", list(v5.columns), "== sample", list(ss.columns))
print("rows", len(v5), "sample", len(ss), "same users/order", (v5.user_id.values == ss.user_id.values).all())
lists = v5.item_id.str.split().map(lambda x: list(map(int, x)))
print("len20 all", (lists.map(len) == 20).all(), "dups", (lists.map(lambda x: len(set(x))) != 20).sum())
items = set(tr.item_id) if "item_id" in tr else None
print("train cols", list(tr.columns))
allitems = set(i for l in lists for i in l)
print("unknown items", len(allitems - set(tr.item_id)))
seen = tr.groupby("user_id").item_id.agg(set)
nseen = sum(len(set(l) & seen.get(u, set())) for u, l in zip(v5.user_id, lists))
print("recommended already-seen items", nseen)
def load(fn):
    d = pd.read_csv(f"{R}/submissions/{fn}")
    return dict(zip(d.user_id, d.item_id.str.split().map(set)))
V = dict(zip(v5.user_id, lists.map(set)))
for fn in ["1118_1256_kwonyeonghun_V7_cat0.3_mlp0.2_w0.5_raw.csv", "1117_2319_kwonyeonghun_V6_cat0.3_w0.5_raw.csv", "1117_1438_kwonyeonghun_V5_k16_w0.5_raw.csv", "1117_1145_kwonyeonghun_V4_k8_w0.5_raw.csv", "1117_1145_kwonyeonghun_V4_k8_w0.7_raw.csv",
           "1117_0332_kwonyeonghun_V3_mix_raw_f3.csv", "1117_0332_kwonyeonghun_V3_qmap_raw_f3.csv"]:
    o = load(fn)
    ov = pd.Series([len({str(i) for i in V[u]} & o[u]) for u in V])
    print(f"overlap vs {fn}: mean {ov.mean():.2f}/20, users identical {(ov == 20).mean():.1%}")
