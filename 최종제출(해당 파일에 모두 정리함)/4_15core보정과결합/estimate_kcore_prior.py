"""15-core 구조로 상품별 test 등장 수 기대값 추정 (15-core 보정의 1단계) — 담당: kwonyeonghun (권영훈)

관찰: 전체 데이터는 사용자·상품 모두 15번 이상 등장하는 15-core이고, test는 사용자마다 기록의 round(0.2n)을 떼어 낸 것이다.
  train에 c번 등장한 상품의 원래 등장 수 n ≥ 15, 상호작용마다 train에 남을 확률 q = train / (train + test).
  c ~ Binomial(n, q). n의 분포 π를 NPMLE(EM)로 추정한 뒤 E[test | c] = E[n − c | c].
비교: 로컬 검증(무작위로 train 일부를 가림)으로 학습한 랭커는 test ≈ c (1 − q) / q 에 비례한다고 배운다.
  → c가 작은 상품일수록 실제 test에 더 많다 (c 7: 약 5배, 10: 2.3배, 12: 1.4배, 15 이상: 약 0.95배).
결과: outputs/kcore_Et.npy (열: c, E[test | c], 비례 기대) → rescore_and_combine.py가 배율 b(c) = E / 비례 기대로 쓴다.

    python "최종제출(해당 파일에 모두 정리함)/4_15core보정과결합/estimate_kcore_prior.py"
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(OUTPUT_DIR / "kcore_Et.npy"))
a = ap.parse_args()

tr = load_train()
ci = tr.item_id.value_counts()
TEST = 146789  # 사용자별 round(0.2 n) 합 (train 수에서 역산)
q = len(tr) / (len(tr) + TEST)
CMAX, NMAX = 120, 170
cs = np.arange(1, CMAX + 1)
obs = np.bincount(np.minimum(ci.values, CMAX + 1), minlength=CMAX + 2)[1:CMAX + 1].astype(float)
ns = np.arange(15, NMAX + 1)
L = binom.pmf(cs[:, None], ns[None, :], q)
pi = np.ones(len(ns)) / len(ns)
for _ in range(5000):
    m = L * pi
    post = m / (m.sum(1, keepdims=True) + 1e-300)
    pi = (obs[:, None] * post).sum(0)
    pi /= pi.sum()
m = L * pi
post = m / (m.sum(1, keepdims=True) + 1e-300)
Et = (post * (ns[None, :] - cs[:, None])).sum(1)
naive = cs * (1 - q) / q
fit = m.sum(1) / m.sum() * obs.sum()
print(f"q = {q:.4f}")
print("train 수 7~16 상품 수 — 관측:", obs[6:16].astype(int).tolist())
print("                   추정 분포로 재현:", np.round(fit[6:16]).astype(int).tolist())
print(" c | 상품 수 | E[test|c] | 비례 기대 | 배율")
for c in (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 25, 30, 40, 60):
    print(f"{c:3d} | {int(obs[c - 1]):6d} | {Et[c - 1]:8.2f} | {naive[c - 1]:8.2f} | {Et[c - 1] / naive[c - 1]:5.2f}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.save(a.out, np.c_[cs, Et, naive])
print(f"저장: {a.out}")
