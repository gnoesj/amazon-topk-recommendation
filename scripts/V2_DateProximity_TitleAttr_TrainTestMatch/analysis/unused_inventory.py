"""안 쓰는 데이터 조사 1: 메타데이터 필드 목록·채움 비율, 아이템 번호/파일 순서에 숨은 정보가 있는지."""
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR, N_ITEMS  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.split import split_per_user  # noqa: E402

rows = [json.loads(l) for l in open(DATA_DIR / "item_meta.jsonl", encoding="utf-8")]
ids = np.array([r["item_id"] for r in rows])
print("== (1) item_meta.jsonl 줄 순서")
print(f"  item_id 오름차순 정렬 여부: {bool((np.diff(ids) > 0).all())}  (첫 5개 {ids[:5].tolist()})")

print("\n== (2) details 안의 항목 (채움 비율, 고유값 수, 예시)")
keys = Counter(k for r in rows for k in (r.get("details") or {}))
for k, c in keys.most_common(28):
    vals = [str((r.get("details") or {}).get(k)) for r in rows if k in (r.get("details") or {})]
    print(f"  {k[:34]:34s} {c / len(rows) * 100:5.1f}%  고유 {len(set(vals)):>6}  예: {vals[0][:70]!r}")
print(f"  (항목 종류 총 {len(keys)}개)")

print("\n== (3) 그 밖의 필드")
print("  main_category:", Counter(r.get("main_category") for r in rows).most_common(5))
print(f"  description 있음 {np.mean([bool(r.get('description')) for r in rows]) * 100:.1f}% | "
      f"features 개수 중앙값 {np.median([len(r.get('features') or []) for r in rows]):.0f} | "
      f"images 개수 중앙값 {np.median([len(r.get('images') or []) for r in rows]):.0f}")
print("  categories 깊이 분포:", sorted(Counter(len(r.get("categories") or []) for r in rows).items()))
print("  features 예시:", [f[:40] for f in (rows[0].get("features") or [])[:6]])
print("  images variant 종류:", Counter(im.get("variant") for r in rows for im in (r.get("images") or [])).most_common(8))

print("\n== (4) 아이템 번호(item_id)가 가까우면 관련이 있는가")
tr, va = split_per_user(load_train())
X = to_csr(tr)
C = (X.T @ X).tocsr()
store = pd.factorize(pd.Series([r.get("store") or "__na__" for r in rows]).reindex(np.argsort(ids)).to_numpy())[0]
order = np.argsort(ids)
cats = [">".join((rows[j].get("categories") or [])[1:]) for j in order]
leaf = pd.factorize(pd.Series(cats))[0]
rng = np.random.default_rng(0)
i = np.arange(N_ITEMS - 100)
for d in (1, 2, 5, 20, 100):
    co = np.asarray(C[i, i + d]).ravel() > 0
    print(f"  번호 차이 {d:>3}: 함께 구매된 쌍 {co.mean() * 100:5.2f}%  같은 브랜드 {np.mean(store[i] == store[i + d]) * 100:5.2f}%  "
          f"같은 세부 카테고리 {np.mean(leaf[i] == leaf[i + d]) * 100:5.2f}%")
j = rng.integers(0, N_ITEMS, len(i))
co = np.asarray(C[i, j]).ravel() > 0
print(f"  무작위 쌍    : 함께 구매된 쌍 {co.mean() * 100:5.2f}%  같은 브랜드 {np.mean(store[i] == store[j]) * 100:5.2f}%  "
      f"같은 세부 카테고리 {np.mean(leaf[i] == leaf[j]) * 100:5.2f}%")
pop = np.asarray(X.sum(0)).ravel()
print(f"  item_id와 인기도 상관(Spearman) {pd.Series(pop).corr(pd.Series(np.arange(N_ITEMS)), method='spearman'):+.3f}")
first_ts = tr.groupby("item_id")["timestamp"].min().reindex(range(N_ITEMS))
print(f"  item_id와 첫 리뷰 시점 상관(Spearman) {first_ts.corr(pd.Series(np.arange(N_ITEMS)), method='spearman'):+.3f}")
