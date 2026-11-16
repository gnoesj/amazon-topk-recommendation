"""로컬 평가 == 리더보드 평가인지 검증.  usage: python -I verify_eval.py <repo_copy> <scratch_out>"""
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
REPO, OUT = _REPO, _REPO / "outputs" / "eval_check"
from src.config import N_ITEMS  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.topk import topk_batched  # noqa: E402


def official(sub: pd.DataFrame, sol: pd.DataFrame, k=20):
    """대회 페이지 수식을 문자열 CSV 기준으로 그대로 구현 (src 코드와 독립)."""
    pred = dict(zip(sub.user_id, sub.item_id.astype(str).str.split()))
    hits = denom = 0
    for u, g in zip(sol.user_id, sol.item_id.astype(str).str.split()):
        g = set(g)
        hits += len(set(pred.get(u, [])[:k]) & g)
        denom += min(len(g), k)
    return hits / denom


print("=== [1] 경계 사례: src.metrics vs 공식 수식")
cases = {
    "정답 25개, 추천 20개 전부 적중": ({0: list(range(20))}, {0: set(range(25))}),       # 20/20 = 1.0
    "정답 1개 적중 + 정답 3개 0적중": ({0: [1] + list(range(100, 119)), 1: list(range(200, 220))},
                                {0: {1}, 1: {5, 6, 7}}),                                  # 1/4
    "21번째 아이템이 정답 (잘림)": ({0: list(range(100, 120)) + [7]}, {0: {7}}),            # 0
    "유저별 평균이면 0.5, 전체합이면 0.2": ({0: [1] + list(range(100, 119)), 1: list(range(200, 220))},
                                     {0: {1}, 1: {2, 3, 4, 5}}),                          # 1/5
}
for name, (recs, gt) in cases.items():
    sub = pd.DataFrame({"user_id": list(recs), "item_id": [" ".join(map(str, v)) for v in recs.values()]})
    sol = pd.DataFrame({"user_id": list(gt), "item_id": [" ".join(map(str, sorted(v))) for v in gt.values()]})
    a, b = recall_at_k(recs, gt), official(sub, sol)
    print(f"  {'OK ' if abs(a-b) < 1e-12 else 'BAD'} {name}: src={a:.4f} official={b:.4f}")

print("\n=== [2] 파일 왕복: 제출 CSV로 저장 → 다시 읽어 공식 수식으로 채점")
train = load_train()
tr, va = split_per_user(train)
gt = gt_from_df(va)
users = np.fromiter(gt.keys(), dtype=np.int32)
pop = np.bincount(tr["item_id"], minlength=N_ITEMS).astype(np.float32)
recs = topk_batched(lambda u: np.broadcast_to(pop, (len(u), N_ITEMS)), users, to_csr(tr))
OUT.mkdir(exist_ok=True)
pd.DataFrame({"user_id": users, "item_id": [" ".join(map(str, recs[int(u)])) for u in users]}).to_csv(OUT / "sub.csv", index=False)
pd.DataFrame({"user_id": list(gt), "item_id": [" ".join(map(str, sorted(v))) for v in gt.values()]}).to_csv(OUT / "sol.csv", index=False)
mem = recall_at_k(recs, gt)
fil = official(pd.read_csv(OUT / "sub.csv"), pd.read_csv(OUT / "sol.csv"))
print(f"  메모리 계산 {mem:.6f} | CSV 왕복 {fil:.6f} | {'일치' if abs(mem-fil) < 1e-12 else '불일치'}")
seen = tr.groupby("user_id").item_id.apply(set)
print("  val 정답 중 로컬 train에 있는 아이템:", sum(len(g & seen[u]) for u, g in gt.items()), "(0이어야 함)")
print("  val 유저 수:", len(gt), "/ 36043 | 정답 20개 초과 유저:", sum(len(g) > 20 for g in gt.values()))

print("\n=== [3] test 분할 규칙 역추적 (유저별 train 건수 히스토그램)")
n_tr = train.groupby("user_id").size()
h = n_tr.value_counts().sort_index()
print("  train 건수별 유저 수 (12~40):")
print("  " + " ".join(f"{n}:{h.get(n,0)}" for n in range(12, 41)))
# 가설: 원래 유저 건수 n, test = f(n), train = n - f(n). 두 n이 같은 train 값으로 모이면 그 값에 '스파이크'가 생김
hyps = {
    "round(0.1n) 은행가 반올림, 최소1": lambda n: np.maximum(1, np.round(n * 0.1)),
    "round(0.1n) 사사오입, 최소1": lambda n: np.maximum(1, np.floor(n * 0.1 + 0.5)),
    "floor(0.1n), 최소1": lambda n: np.maximum(1, np.floor(n * 0.1)),
    "ceil(0.1n)": lambda n: np.ceil(n * 0.1),
    "test 정확히 1개 (leave-one-out)": lambda n: np.ones_like(n, dtype=float),
}
obs = np.array([h.get(n, 0) for n in range(12, 200)], dtype=float)
spike = obs[1:-1] / ((obs[:-2] + obs[2:]) / 2 + 1e-9)          # 이웃 평균 대비 배율 (n=13..198)
for name, f in hyps.items():
    n = np.arange(5, 400)
    t = n - f(n)
    double = {int(v) for v in t if (t == v).sum() >= 2 and 13 <= v <= 198}
    if not double:
        print(f"  {name:28s} → 겹치는 값 없음 (스파이크 예측 없음)")
        continue
    idx = [v - 13 for v in sorted(double)]
    other = np.setdiff1d(np.arange(len(spike)), idx)
    print(f"  {name:28s} → 예측 스파이크 위치 평균배율 {spike[idx].mean():.2f} vs 나머지 {spike[other].mean():.2f}"
          f"  (예: {sorted(double)[:6]})")
print("  관측 배율 상위 8개 위치:", sorted((np.argsort(-spike)[:8] + 13).tolist()))
