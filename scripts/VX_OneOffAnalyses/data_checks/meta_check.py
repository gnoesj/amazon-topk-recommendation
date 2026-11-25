import sys
sys.path.insert(0, r"C:/Users/dksdi/dm_work/gnoesj")
import pandas as pd
import src.data as SD
print([n for n in dir(SD) if n.startswith("load")])
m = SD.load_item_meta() if hasattr(SD, "load_item_meta") else SD.load_meta()
print(m.shape, list(m.columns))
for c in m.columns:
    s = m[c]
    nn = s.map(lambda x: x is not None and not (isinstance(x, float) and pd.isna(x)) and (len(x) > 0 if hasattr(x, "__len__") and not isinstance(x, str) else str(x) != "")).mean()
    print(f"  {c}: non-empty {nn:.1%}  e.g. {str(s.iloc[0])[:80]!r}")
