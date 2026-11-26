"""[V12 팀 앙상블, 11/26] v3 비중 1.0(LB 0.08567) → 0.9(LB 0.08569)에서 test 목록이 어떻게 바뀌었나 — 담당: kwonyeonghun (권영훈)

정답 없이 볼 수 있는 것만 잰다.
  1. 바뀐 상품의 구성: 빠진 상품과 들어온 상품이 V12·v3에서 각각 몇 위였나
  2. 리더보드 차이를 적중 개수로: 분모 Σ min(|정답|, 20)을 유저별 test 수 = round(0.2 × 전체 구매 수)로 역산
  3. 다른 비중이 1.0·0.9 목록과 유저당 몇 개 다른지
목록은 ens12.py와 같은 규칙으로 다시 만들고, 제출 파일 경로를 주면 똑같은지 확인한다.

    python scripts/V12_L3AEQwenCandidates/analysis/ens_w_test.py <v3 제출 CSV> [<w1.0 제출 CSV> <w0.9 제출 CSV>]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ens12 import KK, MISS3, MISS12  # noqa: E402
from ens_team import v12_ranks  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402


def read_lists(path):
    d = pd.read_csv(path)
    return {int(a): [int(x) for x in s.split()] for a, s in zip(d.user_id, d.item_id)}


v3 = read_lists(sys.argv[1])
r12 = v12_ranks()
order = [int(a) for a in load_test_users()]


def combine(w3, k=KK):
    out = {}
    for u in order:
        d12 = r12.get(u, {})
        rk3 = {it: j + 1 for j, it in enumerate(v3[u])}
        cand = set(rk3) | set(sorted(d12, key=d12.get)[:K])
        sc = {it: w3 / (k + rk3.get(it, MISS3)) + 1.0 / (k + d12.get(it, MISS12)) for it in cand}
        out[u] = sorted(cand, key=lambda it: (-sc[it], rk3.get(it, MISS3)))[:K]
    return out


L1, L9 = combine(1.0), combine(0.9)
if len(sys.argv) > 3:
    assert read_lists(sys.argv[2]) == L1 and read_lists(sys.argv[3]) == L9, "rebuilt lists differ from the submitted files"
    print("rebuilt w1.0 and w0.9 lists are identical to the two submitted files")

rows = []
for u in order:
    rk3 = {it: j + 1 for j, it in enumerate(v3[u])}
    d12 = r12.get(u, {})
    for what, items, L in (("dropped", set(L1[u]) - set(L9[u]), L1[u]), ("added", set(L9[u]) - set(L1[u]), L9[u])):
        for it in items:
            r = d12.get(it)
            rows.append((what, u, "v3 top-20" if it in rk3 else "not in v3",
                         "V12 top-20" if r and r <= K else ("V12 21-100" if r else "V12 >100"), rk3.get(it), r, L.index(it) + 1))
S = pd.DataFrame(rows, columns=["what", "u", "v3", "V12", "r3", "r12", "slot"])
n_users = S.u.nunique()
n_swaps = int((S.what == "added").sum())
print(f"\n1. users changed {n_users:,} / {len(order):,} ({n_users / len(order) * 100:.1f}%), swaps {n_swaps:,} "
      f"({n_swaps / n_users:.2f} per changed user)")
print(S.groupby(["what", "v3", "V12"]).size().rename("items").to_string())
for w in ("dropped", "added"):
    t = S[S.what == w]
    print(f"{w}: v3 rank median {t.r3.median():.0f} (mean {t.r3.mean():.1f}), V12 rank median {t.r12.median():.0f} "
          f"(mean {t.r12.mean():.1f}), slot in the list mean {t.slot.mean():.1f}")

n = load_train().user_id.value_counts()


def n_test_range(m):
    sol = [t for t in range(m + 1) if t == int(np.floor(0.2 * (m + t) + 0.5))]
    return (sol[0], sol[-1]) if sol else (round(m / 4), round(m / 4))


rng = n.map(n_test_range)
den_lo = int(sum(min(a, K) for a, _ in rng))
den_hi = int(sum(min(b, K) for _, b in rng))
print(f"\n2. reconstructed denominator sum min(|GT|,20): {den_lo:,} ~ {den_hi:,} (two rounding solutions for some users)")
for den in (den_lo, den_hi):
    lo, hi = (0.085685 - 0.085675) * den, (0.085695 - 0.085665) * den
    print(f"   den {den:,}: hits at 0.08567 ~ {0.08567 * den:,.0f}, 1 hit = {1 / den:.7f}, "
          f"0.08569 - 0.08567 = +{0.00002 * den:.1f} hits (display rounding +{lo:.1f} ~ +{hi:.1f}), "
          f"top-20 precision {0.08567 * den / (K * len(order)):.4f}")

print("\n3. items per user that differ from the w1.0 / w0.9 lists")
for w in (0.5, 0.67, 0.75, 0.8, 0.85, 0.95, 1.1, 1.25, 1.5):
    rec = combine(w)
    d1 = np.mean([K - len(set(rec[u]) & set(L1[u])) for u in order])
    d9 = np.mean([K - len(set(rec[u]) & set(L9[u])) for u in order])
    print(f"   w {w:<5g} vs w1.0 {d1:.3f}  vs w0.9 {d9:.3f}")
