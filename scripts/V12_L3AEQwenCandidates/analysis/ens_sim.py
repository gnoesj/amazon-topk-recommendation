"""[V12 팀 앙상블 설계 근거, 11/26] 팀원 시스템 대신 권영훈 시스템의 로컬 예측으로 결합 방식을 비교하는 모의 실험 — 담당: kwonyeonghun (권영훈)

팀원 시스템(박준영 v3·v4, 최상윤 V10)은 로컬 예측이 없어 직접 잴 수 없다.
그래서 fold 42 B 유저(로컬 예측이 있는 18,022명)에서 권영훈 시스템으로 같은 상황을 만든다.
  S12 = V12 (전체 점수, 상위 100 순위까지 씀)   → "V12" 역
  S10 = V10 (상위 20 목록만 씀)                 → "v3" 역
  S9·S8·S7·S6 = V9·V8·V7(신경망)·V6(XGBoost+CatBoost) → 세 번째 시스템 역
결합 규칙은 ens12.py와 같다.
  점수 = w / (k + 짝 순위) + 1 / (k + 주 시스템 순위)
  짝 목록에 없으면 30, 주 시스템 상위 100에 없으면 700. 동점이면 짝 순위
  후보 = 각 시스템 상위 20의 합집합
절 구성:
  1절  v3 상위 100(박준영 재실행 점수)을 어떻게 쓸까: 순위 깊이 vs 확률 평균 (→ ens_pavg.py)
  2절  세 번째 목록을 낮은 비중으로 더하기 (최상윤 V10·v4 역), 세 시스템 조합 14개
  3절  최고 조합과 기대값이 비슷한 작은 변형 (k, 짝 비중, 주 시스템 상위 20만), 짝 4개
  4절  v3 비중 0.9(리더보드 0.08569) 기준 변형, 그리고 1.0 → 0.9에서 바뀐 상품의 적중률
Recall@20 분모는 min(|정답|, 20)이다 (v12_local.py와 같음). P(>0)은 유저 부트스트랩 1,000회.

    python scripts/V12_L3AEQwenCandidates/analysis/ens_sim.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

t0 = time.time()
_, va = split_per_user(load_train(), seed=SEED)
gt = va.groupby("user_id")["item_id"].apply(set).to_dict()
vkey = set((va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy()).tolist())


def blend(x, c, m, wc, wm):
    return ((1 - wm) * ((1 - wc) * x + wc * c) + wm * m).astype(np.float32)


def mean_of(names):
    return np.mean([np.load(OUTPUT_DIR / n) for n in names], 0).astype(np.float32)


O = OUTPUT_DIR
d12 = json.loads((O / "V12_local" / "decision.json").read_text())
z12 = np.load(O / "V12_local" / "pred12.npz")
u6, i6 = np.load(O / "V6_local" / "ob_ui.npy")
p10, p9, p8 = (np.load(O / f"V{v}_local" / f"pred{v}.npz") for v in (10, 9, 8))
SYS = {
    "S12": (z12["u"], z12["i"], blend(z12["xgb"], z12[d12["cat"]], z12["mlp"], d12["w_cat"], d12["w_mlp"])),
    "S10": (u6, i6, blend(p10["xgb"], p9["cat"], p10["mlp"], 0.4, 0.5)),  # V10 decision.json: CatBoost는 V9 것, 0.4 / 신경망 0.5
    "S9": (u6, i6, blend(p9["xgb"], p9["cat"], p9["mlp"], 0.4, 0.3)),
    "S8": (u6, i6, blend(p8["xgb"], p8["cat"], p8["mlp"], 0.4, 0.3)),
    "S7": (u6, i6, mean_of([f"V7_local/pred_mlp_s{s}.npy" for s in range(42, 47)])),
    "S6": (u6, i6, ((mean_of(["V6_local/pred_xgb_s42.npy", "V6_local/pred_xgb_s43.npy"])
                     + mean_of(["V6_local/pred_cat_s42.npy", "V6_local/pred_cat_s43.npy"])) / 2).astype(np.float32)),
}
del z12, p10, p9, p8


def ranked(u, i, s, depth=100):
    df = pd.DataFrame({"u": u, "i": i, "s": s})
    df = df[df.u.isin(gt.keys())].sort_values(["u", "s"], ascending=[True, False], kind="stable")
    df["r"] = df.groupby("u").cumcount() + 1
    return df[df.r <= depth].reset_index(drop=True)


R = {n: ranked(*v) for n, v in SYS.items()}
del SYS
users = np.array(sorted(R["S12"].u.unique()))
assert all(set(R[n].u.unique()) == set(users.tolist()) for n in R), "systems cover different users"
pos = {u: j for j, u in enumerate(users)}
den = np.array([min(len(gt[u]), K) for u in users], float)
BOOT = np.random.default_rng(0).integers(0, len(users), size=(1000, len(users)))
print(f"users with local predictions {len(users):,} ({time.time() - t0:.0f}s)", flush=True)


def hits_of(top):
    y = np.fromiter(((int(a) * 100000 + int(b)) in vkey for a, b in zip(top.u.to_numpy(), top.i.to_numpy())), bool, len(top))
    h = np.zeros(len(users))
    np.add.at(h, np.fromiter((pos[int(a)] for a in top.u.to_numpy()[y]), int), 1)
    return h


def topk(C, col, tie=None):
    keys, asc = ["u", col], [True, False]
    if tie:
        keys.append(tie); asc.append(True)
    C = C.sort_values(keys, ascending=asc, kind="stable")
    return C[C.groupby("u").cumcount() < K]


def cands(names, depth=K):
    return pd.concat([R[n].loc[R[n].r <= depth, ["u", "i"]] for n in names]).drop_duplicates()


def rrf_top(parts, k=60):
    """parts: (name, weight, ranks used up to, miss rank); parts[0] = main system, parts[1] = partner (tie-break)."""
    C = cands([p[0] for p in parts])
    sc = np.zeros(len(C))
    for name, w, depth, miss in parts:
        t = R[name]
        C = C.merge(t.loc[t.r <= depth, ["u", "i", "r"]].rename(columns={"r": f"r_{name}"}), on=["u", "i"], how="left")
        C[f"r_{name}"] = C[f"r_{name}"].fillna(miss)
        sc += w / (k + C[f"r_{name}"].to_numpy())
    C["sc"] = sc
    return topk(C, "sc", f"r_{parts[1][0]}")


def rrf(parts, k=60):
    return hits_of(rrf_top(parts, k))


def prob_avg(a, b, w, floor="last", cand_depth=K):
    """a 점수 + w × b 점수. 상위 100에 없는 점수는 그 유저의 100위 점수(floor='last') 또는 0."""
    C = cands([a, b], cand_depth)
    p = np.zeros(len(C))
    for name, wt in ((a, 1.0), (b, w)):
        t = R[name]
        C = C.merge(t[["u", "i", "s"]].rename(columns={"s": f"s_{name}"}), on=["u", "i"], how="left")
        fill = C.u.map(t.groupby("u").s.min()) if floor == "last" else 0.0
        p += wt * C[f"s_{name}"].fillna(fill).to_numpy()
    C["p"] = p
    return hits_of(topk(C, "p"))


def rate(h):
    return h.sum() / den.sum()


def report(name, h, base):
    d = h - base
    bs = d[BOOT].sum(1) / den[BOOT].sum(1)
    print(f"  {name:58s} {rate(h):.5f}  {d.sum() / base.sum() * 100:+.2f}%  net {int(d.sum()):+d} hits  "
          f"CI [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]  P(>0) {np.mean(bs > 0):.2f}", flush=True)
    return d.sum() / base.sum() * 100


print("singles: " + ", ".join(f"{n} {rate(hits_of(R[n][R[n].r <= K])):.5f}" for n in R))
top20 = {n: set(zip(R[n].u[R[n].r <= K], R[n].i[R[n].r <= K])) for n in R}
print("top-20 overlap per user: " + ", ".join(f"{a}-{b} {len(top20[a] & top20[b]) / len(users):.2f}"
                                             for a, b in (("S12", "S10"), ("S12", "S9"), ("S10", "S9"))))

print("\n== 1. v3 top-100 scores: how to use them (S12 = V12, S10 = v3)")
base = rrf([("S12", 1, 100, 700), ("S10", 1, 20, 30)])
print(f"  base = LB-best design (S12 ranks to 100 + S10 top-20 list, k=60, 1:1): {rate(base):.5f}")
report("partner ranks to 100 (miss 700) instead of top-20 list", rrf([("S12", 1, 100, 700), ("S10", 1, 100, 700)]), base)
for w in (0.5, 0.8, 1.0):
    report(f"prob avg S12 + {w}*S10, cand top-20 union, floor 100th", prob_avg("S12", "S10", w), base)
report("prob avg S12 + 1.0*S10, floor 0", prob_avg("S12", "S10", 1.0, floor="zero"), base)
report("prob avg S12 + 1.0*S10, cand top-100 union", prob_avg("S12", "S10", 1.0, cand_depth=100), base)
base2 = rrf([("S10", 1, 100, 700), ("S9", 1, 20, 30)])
print(f"  near-equal pair: base = S10 ranks + S9 list {rate(base2):.5f}")
for w in (0.8, 1.0):
    report(f"prob avg S10 + {w}*S9", prob_avg("S10", "S9", w), base2)

PAIRS = (("S12", "S10"), ("S10", "S9"), ("S10", "S12"), ("S12", "S9"))
print("\n== 2. third list at reduced weight (Sean V10 / v4 analog), change vs each pair's base")
res = {w: [] for w in (0.25, 0.5, 1.0)}
for a, b in PAIRS:
    base = rrf([(a, 1, 100, 700), (b, 1, 20, 30)])
    for c in ("S9", "S8", "S7", "S6"):
        if c in (a, b):
            continue
        row = []
        for w in res:
            h = rrf([(a, 1, 100, 700), (b, 1, 20, 30), (c, w, 20, 30)])
            res[w].append((h - base).sum() / base.sum() * 100)
            row.append(f"w {w:g}: {res[w][-1]:+.2f}%")
        print(f"  {a} + {b} list + {c} list   " + " | ".join(row), flush=True)
print("  mean over 14 triples: " + ", ".join(f"w {w:g} {np.mean(v):+.2f}% (up in {sum(x > 0 for x in v)}/14)" for w, v in res.items()))

print("\n== 3. same-expectation tweaks of the LB-best design, change vs each pair's base")
V3 = {
    "k=30": lambda a, b: rrf([(a, 1, 100, 700), (b, 1, 20, 30)], k=30),
    "k=100": lambda a, b: rrf([(a, 1, 100, 700), (b, 1, 20, 30)], k=100),
    "partner weight 0.9": lambda a, b: rrf([(a, 1, 100, 700), (b, 0.9, 20, 30)]),
    "partner weight 1.1": lambda a, b: rrf([(a, 1, 100, 700), (b, 1.1, 20, 30)]),
    "main system top-20 only (miss 30)": lambda a, b: rrf([(a, 1, 20, 30), (b, 1, 20, 30)]),
}
res = {n: [] for n in V3}
for a, b in PAIRS:
    base = rrf([(a, 1, 100, 700), (b, 1, 20, 30)])
    for n, f in V3.items():
        res[n].append((f(a, b) - base).sum() / base.sum() * 100)
for n, v in res.items():
    print(f"  {n:36s} mean {np.mean(v):+.2f}%  per pair ({', '.join(f'{a}+{b}' for a, b in PAIRS)}): " + ", ".join(f"{x:+.2f}" for x in v))

print("\n== 4. relative to partner weight 0.9 (LB 0.08569): net hits vs w0.9, and the swaps of the step 1.0 -> 0.9")
V4 = {
    "w 0.8": lambda a, b: rrf([(a, 1, 100, 700), (b, 0.8, 20, 30)]),
    "w 0.85": lambda a, b: rrf([(a, 1, 100, 700), (b, 0.85, 20, 30)]),
    "w 0.9 + k=30": lambda a, b: rrf([(a, 1, 100, 700), (b, 0.9, 20, 30)], k=30),
    "w 0.9 + main top-20 only": lambda a, b: rrf([(a, 1, 20, 30), (b, 0.9, 20, 30)]),
    "w 1.0 (old best)": lambda a, b: rrf([(a, 1, 100, 700), (b, 1.0, 20, 30)]),
}
res = {n: [] for n in V4}
for a, b in PAIRS:
    t9 = rrf_top([(a, 1, 100, 700), (b, 0.9, 20, 30)])
    t1 = rrf_top([(a, 1, 100, 700), (b, 1.0, 20, 30)])
    base = hits_of(t9)
    for n, f in V4.items():
        res[n].append(int((f(a, b) - base).sum()))
    k9, k1 = set(zip(t9.u.tolist(), t9.i.tolist())), set(zip(t1.u.tolist(), t1.i.tolist()))
    out, inn = k1 - k9, k9 - k1
    ho = sum((u * 100000 + i) in vkey for u, i in out)
    hi = sum((u * 100000 + i) in vkey for u, i in inn)
    po, pi = ho / len(out), hi / len(inn)
    sd = np.sqrt(len(inn) * pi * (1 - pi) + len(out) * po * (1 - po))
    hb = hits_of(t1).sum()
    print(f"  {a} + {b} list, step 1.0 -> 0.9: swaps {len(inn):,} ({len(inn) / len(users):.3f}/user) | hit rate dropped {po:.4f}, "
          f"added {pi:.4f} (all top-20 {hb / (K * len(users)):.4f}) | net {hi - ho:+d} hits, noise sd ~{sd:.1f}", flush=True)
for n, v in res.items():
    print(f"  {n:26s} net hits vs w0.9 per pair: {v}  sum {sum(v):+d}")
print(f"done ({time.time() - t0:.0f}s)")
