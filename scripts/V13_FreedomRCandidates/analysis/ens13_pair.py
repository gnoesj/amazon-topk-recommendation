"""V13 두 실행(권영훈 PC · 최재성 노드)의 상위 100 순위를 평균한 뒤, 박준영 v3와 권영훈 방식(ens13)으로 결합.

  V13 평균:  s13(i) = 1/(60 + r_a) + 1/(60 + r_b)   (상위 100에 없으면 700, ens13의 V13 빈 순위와 같음)
             → 이 점수로 다시 매긴 순위(1~200)를 V13 순위로 씀
  v3 결합:   score(i) = w3/(60 + v3 순위) + 1/(60 + V13 순위)   (v3 상위 20에 없으면 30, V13 순위에 없으면 700)
             동점은 v3 순위로 (ens13과 같음)

먼저 확인: 실행 하나만 넣으면 기존 ens13 제출 파일(권영훈 w0.9, 최재성 w1)과 바이트까지 같아야 함.

    python -I ens13_pair.py <out_dir>
"""
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SC = Path(r"C:\Users\dksdi\AppData\Local\Temp\claude\6dd2af83362e96b7\fc5cdc9e-6f31-426d-86f9-cf5b2f9ddd97\scratchpad")
REPO = Path(r"C:\Users\dksdi\OneDrive\바탕 화면\Kwon\학교관련\datamining_team")
DATA = REPO / "data" / "ssu-data-science-amazon-top-k-recommendation"
DM = Path(r"C:\Users\dksdi\dm_work\gnoesj")
GR = SC / "gnoesj_result_1128" / "result"
OUT = Path(sys.argv[1])
K, KK, MISS3, MISS13 = 20, 60, 30, 700


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # 기본 자료형만 허용
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_ranks(p):
    with open(p, "rb") as f:
        return SafeUnpickler(f).load()


def load_csv(p):
    s = pd.read_csv(p)
    return {int(u): [int(x) for x in str(r).split()] for u, r in zip(s.user_id, s.item_id)}


ra = load_ranks(DM / "outputs" / "V13" / "v13_ranks100.pkl")       # 권영훈 PC
rb = load_ranks(GR / "v13_ranks100.pkl")                            # 최재성 노드
v3 = load_csv(REPO / "submissions" / "1120_1839_zobbo0408_interacted_ranker_v3.csv")
sample = pd.read_csv(DATA / "sample_submission.csv")
tu = [int(u) for u in sample.user_id]
train = pd.read_csv(DATA / "train.csv", usecols=["user_id", "item_id"])
seen = train.groupby("user_id")["item_id"].apply(set).to_dict()

# 0) 입력 확인
for nm, r, csv in [("권영훈", ra, DM / "submissions" / "1128_0111_kwonyeonghun_V13_frrcand_mlp0.4_w0.5.csv"),
                   ("최재성", rb, GR / "1127_1727_kwonyeonghun_V13_frrcand_mlp0.2_w0.5.csv")]:
    sub = load_csv(csv)
    n100 = np.mean([len(r[u]) for u in tu])
    same = np.mean([sorted(r[u], key=r[u].get)[:K] == sub[u] for u in tu])
    rng = all(sorted(r[u].values()) == list(range(1, len(r[u]) + 1)) for u in tu)
    nseen = sum(len(set(r[u]) & seen.get(u, set())) for u in tu)
    print(f"{nm}: 유저 {len(r):,}, 유저당 {n100:.1f}개, 순위 1..n 연속 {rng}, 이미 산 상품 {nseen}, 상위 20 = 단독 제출 순서까지 같은 유저 {same:.2%}")


def top(r, u, n=K):
    return sorted(r[u], key=r[u].get)[:n]


ov20 = np.mean([len(set(top(ra, u)) & set(top(rb, u))) for u in tu])
ov100 = np.mean([len(set(ra[u]) & set(rb[u])) for u in tu])
print(f"두 V13 겹침: 상위 20 중 {ov20:.2f}개, 상위 100 중 {ov100:.1f}개")


def avg_ranks(rs):
    out = {}
    for u in tu:
        cand = set().union(*(r[u] for r in rs))
        s = {i: sum(1.0 / (KK + r[u].get(i, MISS13)) for r in rs) for i in cand}
        order = sorted(cand, key=lambda i: (-s[i], sum(r[u].get(i, MISS13) for r in rs), i))
        out[u] = {i: k + 1 for k, i in enumerate(order)}
    return out


def ens(d13, w3):
    recs = {}
    for u in tu:
        d = d13[u]
        top13 = sorted(d, key=d.get)[:K]
        ranks3 = {it: k + 1 for k, it in enumerate(v3[u])}
        cand = set(ranks3) | set(top13)
        score = {it: w3 / (KK + ranks3.get(it, MISS3)) + 1.0 / (KK + d.get(it, MISS13)) for it in cand}
        recs[u] = sorted(cand, key=lambda it: (-score[it], ranks3.get(it, MISS3)))[:K]
    return recs


def to_df(recs):
    return pd.DataFrame({"user_id": tu, "item_id": [" ".join(map(str, recs[u])) for u in tu]})


def check(recs):
    assert all(len(v) == K and len(set(v)) == K for v in recs.values())
    assert all(0 <= x < 19547 for v in recs.values() for x in v)
    return sum(len(set(recs[u]) & seen.get(u, set())) for u in tu)


# 1) 재현 확인: 실행 하나 → 기존 ens 파일과 같아야 함
for nm, r, w3, ref in [("권영훈", ra, 0.9, DM / "submissions" / "1128_0111_kwonyeonghun_V13_ens_v3w0.9_rrf60.csv"),
                       ("최재성", rb, 1.0, GR / "1127_1727_kwonyeonghun_V13_ens_v3w1_rrf60.csv")]:
    a = to_df(ens(r, w3)).to_csv(index=False, lineterminator="\r\n" if b"\r\n" in open(ref, "rb").read(200) else "\n")
    print(f"재현 {nm} w{w3:g}: 기존 파일과 바이트 동일 {a.encode() == open(ref, 'rb').read()}")

# 2) 두 실행 평균 → v3 결합
d2 = avg_ranks([ra, rb])
best = load_csv(DM / "submissions" / "1128_0111_kwonyeonghun_V13_ens_v3w0.9_rrf60.csv")
gj = load_csv(GR / "1127_1727_kwonyeonghun_V13_ens_v3w1_rrf60.csv")
OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%m%d_%H%M")
for w3 in (0.9,):
    recs = ens(d2, w3)
    ns = check(recs)
    p = OUT / f"{stamp}_kwonyeonghun_V13pair_ens_v3w{w3:g}_rrf60.csv"
    to_df(recs).to_csv(p, index=False)
    t13 = {u: sorted(d2[u], key=d2[u].get)[:K] for u in tu}
    print(f"\n{p.name}: 이미 산 상품 {ns}")
    print(f"  팀 최고(권영훈 V13+v3, 0.08603)와 겹침 {np.mean([len(set(recs[u]) & set(best[u])) for u in tu]):.2f}/20, "
          f"최재성 V13+v3(0.08601)와 {np.mean([len(set(recs[u]) & set(gj[u])) for u in tu]):.2f}, "
          f"v3와 {np.mean([len(set(recs[u]) & set(v3[u])) for u in tu]):.2f}")
    print(f"  평균 V13 상위 20 vs 권영훈 V13 {np.mean([len(set(t13[u]) & set(top(ra, u))) for u in tu]):.2f}, "
          f"vs 최재성 V13 {np.mean([len(set(t13[u]) & set(top(rb, u))) for u in tu]):.2f}")
print(f"\n두 기존 앙상블끼리 겹침 {np.mean([len(set(best[u]) & set(gj[u])) for u in tu]):.2f}/20")
