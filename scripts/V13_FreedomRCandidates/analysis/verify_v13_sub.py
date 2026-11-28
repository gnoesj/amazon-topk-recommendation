"""V13 제출 파일 검증: 형식(샘플과 같은 유저·순서), 유저당 20개 중복 없음, 유효 item, 이미 본 상품 없음 + 기존 제출과 겹침."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(r"C:\Users\dksdi\OneDrive\바탕 화면\Kwon\학교관련\datamining_team")
DATA = REPO / "data" / "ssu-data-science-amazon-top-k-recommendation"
DM = Path(r"C:\Users\dksdi\dm_work\gnoesj\submissions")

sample = pd.read_csv(DATA / "sample_submission.csv")
train = pd.read_csv(DATA / "train.csv", usecols=["user_id", "item_id"])
n_items = int(pd.read_json(DATA / "item_meta.jsonl", lines=True).shape[0])
seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
print(f"sample {len(sample):,} users, items in meta {n_items:,}, train max item {train.item_id.max()}")


def load(p):
    s = pd.read_csv(p)
    return s, {int(u): [int(x) for x in str(r).split()] for u, r in zip(s.user_id, s.item_id)}


def check(p):
    s, d = load(p)
    bad = []
    if list(s.columns) != list(sample.columns):
        bad.append(f"columns {list(s.columns)}")
    if not np.array_equal(s.user_id.to_numpy(), sample.user_id.to_numpy()):
        bad.append("user order differs from sample")
    lens = np.array([len(v) for v in d.values()])
    uniq = np.array([len(set(v)) for v in d.values()])
    rng = all(0 <= x < n_items for v in d.values() for x in v)
    seen_hits = sum(len(set(v) & seen.get(u, set())) for u, v in d.items())
    print(f"\n{p.name}\n  rows {len(s):,}, len 20 all: {bool((lens == 20).all())}, no dup: {bool((uniq == 20).all())}, "
          f"item range ok: {rng}, seen items: {seen_hits}, problems: {bad or 'none'}")
    return d


v13 = check(DM / "1128_0111_kwonyeonghun_V13_frrcand_mlp0.4_w0.5.csv")
ens = check(DM / "1128_0111_kwonyeonghun_V13_ens_v3w0.9_rrf60.csv")
_, v12 = load(REPO / "submissions" / "1121_1156_kwonyeonghun_V12_l3qcand_cat_full0_mlp0.4_w0.5.csv")
_, best = load(REPO / "submissions" / "1126_1724_kwonyeonghun_V12_ens_v3_v3w0.9_rrf60.csv")
_, v3 = load(REPO / "submissions" / "1120_1839_zobbo0408_interacted_ranker_v3.csv")


def ov(a, b):
    return np.mean([len(set(a[u]) & set(b[u])) for u in a])


print(f"\noverlap /20 per user:  V13 vs V12 {ov(v13, v12):.2f} | V13 vs v3 {ov(v13, v3):.2f} | V12 vs v3 {ov(v12, v3):.2f}")
print(f"                       ens13 vs team-best(V12+v3 0.9) {ov(ens, best):.2f} | ens13 vs V13 {ov(ens, v13):.2f}")
