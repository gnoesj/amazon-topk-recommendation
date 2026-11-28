"""H1 test: user order = first appearance while iterating an item-grouped raw file.

Prediction under H1: for an item Y, users whose earliest item is Y form a contiguous run, and every
other holder of Y appears BEFORE that run. So holders of Y found well after Y's last block of
consecutive holders should be (almost) absent. Compared with a shuffled-order baseline.
"""
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

D = sys.argv[1]
pat = re.compile(r'"user_id": (\d+), "item_id": (\d+)')
us, its = [], []
with open(f"{D}/train_reviews.jsonl", encoding="utf-8") as f:
    for line in f:
        m = pat.search(line)
        us.append(int(m.group(1))); its.append(int(m.group(2)))
us, its = np.array(us), np.array(its)
chg = np.r_[True, us[1:] != us[:-1]]
blocks = us[chg]
print("rows", len(us), "user blocks", len(blocks), "unique users", len(set(blocks.tolist())))
pos = {u: p for p, u in enumerate(blocks)}
tr = pd.read_csv(f"{D}/train.csv")
print("train rows", len(tr), "file rows", len(us))


def analyse(posmap, tag):
    P = tr.user_id.map(posmap).to_numpy()
    hold = defaultdict(list)
    for p, y in zip(P, tr.item_id.to_numpy()):
        hold[y].append(p)
    n_items_block = 0
    after = []          # distance of holders after the end of the item's last >=2 block
    tot_holders = 0
    for y, ps in hold.items():
        ps = np.sort(np.array(ps))
        tot_holders += len(ps)
        cons = np.flatnonzero(np.diff(ps) == 1)          # ps[k], ps[k+1] consecutive
        if len(cons) == 0:
            continue
        n_items_block += 1
        end = ps[cons[-1] + 1]
        d = ps[ps > end] - end
        after.extend(d.tolist())
    after = np.array(after)
    print(f"[{tag}] items with a >=2 consecutive block: {n_items_block:,}/{len(hold):,}; "
          f"holders after last block: {len(after):,} of {tot_holders:,} holders")
    if len(after):
        for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 10), (11, 100), (101, 1000), (1001, 10**9)]:
            print(f"   distance {lo}-{hi}: {((after >= lo) & (after <= hi)).sum():,}")
    return n_items_block


analyse(pos, "file order")
rng = np.random.default_rng(0)
perm = rng.permutation(len(blocks))
analyse({u: perm[p] for u, p in pos.items()}, "shuffled")
