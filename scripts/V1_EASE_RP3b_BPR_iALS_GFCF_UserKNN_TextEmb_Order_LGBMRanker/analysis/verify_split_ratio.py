"""test 분할 비율 역추적 + 검증 비율 0.1 vs 0.2 비교.  usage: python -I verify_split_ratio.py <repo_copy>"""
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
REPO = _REPO
from src.data import load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from sean237333_probe_split import MODELS  # noqa: E402

train = load_train()
n_tr = train.groupby("user_id").size()
h = n_tr.value_counts().sort_index()
T = np.arange(13, 61)                               # 유저 수가 충분한 구간만 사용
obs = np.array([h.get(t, 0) for t in range(12, 62)], dtype=float)
logspike = np.log(obs[1:-1]) - 0.5 * (np.log(obs[:-2]) + np.log(obs[2:]))   # t=13..60, 이웃 기하평균 대비

print("=== [A] 가설별 적합도: 예측 스파이크 위치의 평균 로그배율 (클수록 잘 맞음)")
rows = []
for r in (0.10, 0.15, 0.20, 0.25, 0.30):
    for rname, f in (("round", np.round), ("floor", np.floor), ("ceil", np.ceil)):
        n = np.arange(5, 200)
        t = n - np.maximum(1, f(n * r))
        vals, cnt = np.unique(t, return_counts=True)
        dbl = set(vals[cnt >= 2].tolist()) & set(T.tolist())
        if not dbl:
            continue
        m = np.isin(T, sorted(dbl))
        rows.append((logspike[m].mean() - logspike[~m].mean(), r, rname, sorted(dbl)[:6], int(t.min())))
for score, r, rname, ex, tmin in sorted(rows, reverse=True)[:6]:
    print(f"  test = {rname}({r:.2f}·n): 점수 {score:+.3f}  예측 스파이크 {ex}...")
print("  관측 스파이크(로그배율 상위 7):", sorted((T[np.argsort(-logspike)[:7]]).tolist()))

print("\n=== [B] test = round(0.2·n) 가정 시 test 규모 추정")
inv = {}
for n in range(15, 2000):
    inv.setdefault(n - int(np.round(n * 0.2)), []).append(n)
est_test = sum(np.mean(inv[t]) - t for t in n_tr.values)
print(f"  train 최소 {n_tr.min()} → 원래 최소 {min(inv[n_tr.min()])}건 (15-core 필터로 보임)")
print(f"  추정 test 건수 ≈ {est_test:,.0f} (유저당 평균 {est_test/len(n_tr):.2f}개), 로컬 10% val = 58,726 (유저당 1.63개)")
print(f"  test 정답 20개 초과(분모가 20으로 잘리는) 유저 ≈ {(n_tr >= 83).sum()}명")

print("\n=== [C] 검증 비율 0.1 vs 0.2 (random / temporal)")
for ratio in (0.1, 0.2):
    for mode in ("random", "temporal"):
        tr, va = split_per_user(train, val_ratio=ratio, mode=mode)
        gt = gt_from_df(va)
        users = np.fromiter(gt.keys(), dtype=np.int32)
        seen = to_csr(tr)
        s = {k: recall_at_k(topk_batched(mk(tr), users, seen), gt) for k, mk in MODELS.items()}
        print(f"  ratio={ratio} {mode:8s} val {len(va):>7,}행 (유저당 {len(va)/len(gt):.2f}) | "
              + " ".join(f"{k}={v:.5f}" for k, v in s.items())
              + f" | itemknn/pop_time={s['itemknn']/s['pop_time_90d']:.2f}")
