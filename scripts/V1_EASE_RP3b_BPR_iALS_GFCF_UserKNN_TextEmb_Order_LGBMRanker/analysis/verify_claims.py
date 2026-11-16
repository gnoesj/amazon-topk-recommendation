import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR  # noqa: E402
D = Path(DATA_DIR)
NU, NI = 36043, 19547

tr = pd.read_csv(D / "train.csv")
te = pd.read_csv(D / "test.csv")
ss = pd.read_csv(D / "sample_submission.csv")

print("=== [1] train.csv 결측/중복/범위")
print("rows", len(tr), "| nulls", tr.isna().sum().to_dict())
print("완전 중복 행", tr.duplicated().sum(), "| (user,item) 중복", tr.duplicated(["user_id", "item_id"]).sum())
print("user range", tr.user_id.min(), tr.user_id.max(), "nunique", tr.user_id.nunique())
print("item range", tr.item_id.min(), tr.item_id.max(), "nunique", tr.item_id.nunique())
print("rating dist", tr.rating.value_counts().sort_index().to_dict())
ts = pd.to_datetime(tr.timestamp, unit="ms")
print("timestamp", ts.min(), "~", ts.max(), "| 같은 유저·같은 시각 중복", tr.duplicated(["user_id", "timestamp"]).sum())

print("\n=== [2] 신규 사용자/아이템")
print("test rows", len(te), "unique", te.user_id.nunique(), "nulls", te.user_id.isna().sum())
print("test 유저 중 train에 없는 유저", len(set(te.user_id) - set(tr.user_id)))
ic = tr.item_id.value_counts()
print("train에 한 번도 안 나온 아이템", NI - tr.item_id.nunique())
uc = tr.user_id.value_counts()
print("유저당 train 수: min", uc.min(), "median", uc.median(), "mean %.2f" % uc.mean(), "max", uc.max())
print("아이템당 train 수: min", ic.min(), "median", ic.median(), "mean %.2f" % ic.mean(), "max", ic.max())
print("train 1~4건 유저 수", (uc < 5).sum(), "| 1~4건 아이템 수", (ic < 5).sum())

print("\n=== [3] 밀도")
print("density = %.4f%%" % (len(tr) / (NU * NI) * 100))

print("\n=== [4] 리뷰 파일 순서/키")
rv = pd.read_json(D / "train_reviews.jsonl", lines=True)
print("rows", len(rv), "| 같은 위치 일치", int(((rv.user_id.values == tr.user_id.values) & (rv.item_id.values == tr.item_id.values)).sum()))
m = tr.merge(rv[["user_id", "item_id"]], on=["user_id", "item_id"], how="outer", indicator=True)
print("키 merge 결과", m["_merge"].value_counts().to_dict())
print("리뷰 결측", rv.isna().sum().to_dict())
print("빈 text", (rv.text.fillna("").str.strip() == "").sum(), "| 빈 title", (rv.title.fillna("").str.strip() == "").sum())

print("\n=== [5] 메타데이터 결측 + 평점 집계값")
rows = [json.loads(l) for l in open(D / "item_meta.jsonl", encoding="utf-8")]
meta = pd.DataFrame(rows)
print("rows", len(meta), "unique item_id", meta.item_id.nunique(), "| columns", list(meta.columns))


def empty(v):
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    if isinstance(v, (str, list, dict)) and len(v) == 0:
        return True
    if isinstance(v, str) and v.strip().lower() in ("", "none", "nan"):
        return True
    return False


for c in meta.columns:
    r = meta[c].map(empty).mean()
    print(f"  {c:15s} 비어있음 {r*100:5.1f}%")
meta = meta.set_index("item_id").sort_index()
rn = pd.to_numeric(meta.rating_number, errors="coerce")
ar = pd.to_numeric(meta.average_rating, errors="coerce")
cnt = ic.reindex(meta.index, fill_value=0)
mean_r = tr.groupby("item_id").rating.mean().reindex(meta.index)
print("rating_number: median", rn.median(), "| train 건수 median", cnt.median())
print("rating_number < train 건수인 아이템", int((rn < cnt).sum()), "/", len(rn))
print("rating_number == train 건수인 아이템", int((rn == cnt).sum()))
print("Spearman(rating_number, train 건수) = %.3f" % rn.corr(cnt, method="spearman"))
print("Pearson(average_rating, train 평균평점) = %.3f" % ar.corr(mean_r))
dfa = meta["details"].map(lambda d: isinstance(d, dict) and "Date First Available" in d).mean()
dep = meta["details"].map(lambda d: isinstance(d, dict) and "Department" in d).mean()
print("details: 'Date First Available' 보유 %.1f%%, 'Department' 보유 %.1f%%" % (dfa * 100, dep * 100))

print("\n=== [6] sample_submission")
lens = ss.item_id.str.split().map(len)
print("rows", len(ss), "| users == test", set(ss.user_id) == set(te.user_id), "| 20개 아닌 행", int((lens != 20).sum()))
seen = tr.groupby("user_id").item_id.apply(set)
ov = sum(len(set(map(int, s.split())) & seen[u]) for u, s in zip(ss.user_id, ss.item_id))
print("샘플이 train 이미 본 아이템을 추천한 개수", ov, "(랜덤이면 기대값 ≈ %.0f)" % (len(tr) * 20 / NI))
allitems = pd.Series(np.concatenate(ss.item_id.str.split().map(lambda x: list(map(int, x))).values))
print("샘플에 등장한 아이템 종류", allitems.nunique(), "| 가장 많이 나온 아이템 빈도", allitems.value_counts().iloc[0])
