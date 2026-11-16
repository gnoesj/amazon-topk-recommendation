"""가설: 아이템 i를 가진 유저는 블록 위치 pos(i) 이하에만 존재한다 (i의 '진입 구간'이 맨 끝).
검증: (1) 아이템별 유저 위치 분포의 끝이 연속 구간인가  (2) 숨긴 정답 (u,i)는 maxpos(i) >= pos(u)를 만족하는가"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR, N_USERS, N_ITEMS
from src.data import load_train
from src.split import split_per_user

rv = pd.read_json(DATA_DIR / "train_reviews.jsonl", lines=True)[["user_id"]]
first = rv.reset_index().groupby("user_id")["index"].min().sort_values()
pos = np.empty(N_USERS, np.int64); pos[first.index.to_numpy()] = np.arange(N_USERS)
train = load_train(); tr, va = split_per_user(train)
tr = tr.assign(p=pos[tr.user_id.to_numpy()]); va = va.assign(p=pos[va.user_id.to_numpy()])

g = tr.groupby("item_id")["p"]
maxpos = g.max().reindex(range(N_ITEMS)).to_numpy(); minpos = g.min().reindex(range(N_ITEMS)).to_numpy()
cnt = g.size().reindex(range(N_ITEMS)).to_numpy()
print("== (0) 아이템별 유저 위치 범위")
print(f"  minpos 중앙값 {np.median(minpos):.0f}, maxpos 중앙값 {np.median(maxpos):.0f} (전체 위치 0~{N_USERS-1})")
q = np.percentile(maxpos, [1, 5, 25, 50, 75, 95, 99]); print("  maxpos 분위수 1/5/25/50/75/95/99%:", q.astype(int).tolist())
q = np.percentile(minpos, [1, 5, 25, 50, 75, 95, 99]); print("  minpos 분위수 1/5/25/50/75/95/99%:", q.astype(int).tolist())

print("== (1) 아이템별 위치 정렬 시 맨 끝/맨 앞 2명이 인접(차이 ≤ 2)한 비율")
srt = tr.sort_values(["item_id", "p"])
top2 = srt.groupby("item_id")["p"].apply(lambda s: s.to_numpy()[-1] - s.to_numpy()[-2])
bot2 = srt.groupby("item_id")["p"].apply(lambda s: s.to_numpy()[1] - s.to_numpy()[0])
print(f"  맨 끝 2명 인접: {np.mean(top2 <= 2)*100:.1f}%   맨 앞 2명 인접: {np.mean(bot2 <= 2)*100:.1f}%")
d = srt.groupby("item_id")["p"].diff().dropna()
print(f"  (참고) 모든 연속 쌍 중 인접 비율: {np.mean(d <= 2)*100:.2f}%")

print("== (2) 숨긴 정답 (u,i): 유저 위치 pos(u)와 아이템 범위 [minpos, maxpos]의 관계")
rng = np.random.default_rng(0)
pop = cnt / cnt.sum()
def rel(items, p, name):
    a, b = minpos[items], maxpos[items]
    print(f"  [{name}] pos(u) > maxpos(i): {np.mean(p > b)*100:5.2f}%   pos(u) < minpos(i): {np.mean(p < a)*100:5.2f}%   범위 안: {np.mean((p >= a) & (p <= b))*100:5.2f}%")
rel(va.item_id.to_numpy(), va.p.to_numpy(), "실제 정답       ")
rel(rng.choice(N_ITEMS, len(va), p=pop), va.p.to_numpy(), "인기 비례 무작위")
rel(rng.integers(0, N_ITEMS, len(va)), va.p.to_numpy(), "균등 무작위     ")

print("== (3) 유저 위치와 그 유저 아이템들의 '위치 순위' — 유저는 아이템 유저목록의 어디쯤에 있나")
# 각 (u,i) train 쌍에서 u가 i의 유저들 중 위치 백분위 (0=맨 앞, 1=맨 끝)
r = srt.groupby("item_id")["p"].rank(pct=True)
print("  train 쌍의 백분위 분포(10분위):", np.round(np.percentile(r, np.arange(10, 100, 10)), 2).tolist())
