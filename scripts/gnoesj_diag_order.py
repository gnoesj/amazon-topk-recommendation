"""순서 정보(Ordering Artifact) 재점검 (23단계) — 담당: gnoesj (최재성)

1위 팀의 큰 상승(0.078 → 0.089)이 순서 정보를 더 잘 쓴 결과일 수 있어서, 블록 순서에 우리가 못 쓴 구조가 남았는지 확인한다.
  1. 블록 순서와 유저 속성(첫·마지막·중앙 리뷰 시각, 이력 길이)의 상관
  2. 블록 안 리뷰 순서와 시간의 관계
  3. 거리별로 이웃 유저와 아이템을 공유하는 비율 (신호가 얼마나 멀리까지 가나)
  4. 샌드위치 규칙: 양옆 이웃이 모두 가진 아이템을 가운데 유저가 안 가졌으면 정답일까 (검증 fold 42)
  5. "원본이 아이템 순 정렬 → 유저는 첫 등장 순" 가설: 그렇다면 정답 아이템은 그 아이템 보유자 범위 안에 놓여야 함

    python scripts/gnoesj_diag_order.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gnoesj_features import load_block_rank  # noqa: E402

from src.config import DATA_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


def main():
    train = load_train()
    rank = load_block_rank()
    U = np.argsort(rank)
    g = train.groupby("user_id")
    st = pd.DataFrame({"첫 리뷰": g.timestamp.min(), "마지막 리뷰": g.timestamp.max(),
                       "중앙 리뷰": g.timestamp.median(), "이력 길이": g.size()})
    print("[1] spearman(블록 순서, ·):", {c: round(spearmanr(rank[st.index], st[c])[0], 3) for c in st})

    rows = []
    with open(DATA_DIR / "train_reviews.jsonl", encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n >= 200_000:
                break
            d = json.loads(line)
            rows.append((d["user_id"], d["item_id"]))
    J = pd.DataFrame(rows, columns=["user_id", "item_id"]).merge(train, on=["user_id", "item_id"])
    J["pos"] = J.groupby("user_id").cumcount()
    J = J[J.groupby("user_id").user_id.transform("size") >= 5]
    r = J.groupby("user_id").apply(lambda x: spearmanr(x.pos, x.timestamp)[0], include_groups=False).mean()
    print(f"[2] 블록 안 리뷰 순서 vs 시각 spearman 평균: {r:.3f}")

    items = {u: set(s) for u, s in g.item_id}
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(U), 20000), rng.integers(0, len(U), 20000)
    base = np.mean([len(items[U[i]] & items[U[j]]) > 0 for i, j in zip(a, b)])
    share = {d: np.mean([len(items[U[k]] & items[U[k + d]]) > 0 for k in range(0, len(U) - d, 3)])
             for d in (1, 2, 3, 5, 10, 30, 100, 300)}
    print(f"[3] 아이템 1개 이상 공유 비율 — 무작위 쌍 {base:.4f}, 거리별 "
          + "  ".join(f"{d}:{v:.4f}" for d, v in share.items()))

    tr, va = split_per_user(train, seed=42)
    I = {u: set(s) for u, s in tr.groupby("user_id").item_id}
    V = {u: set(s) for u, s in va.groupby("user_id").item_id}
    denom = sum(min(len(v), 20) for v in V.values())
    E = set()
    for w in (1, 2, 3):
        hit = tot = 0
        for k in range(len(U)):
            u = U[k]
            if u not in V:
                continue
            left = set().union(*[I.get(U[k - j], E) for j in range(1, w + 1) if k - j >= 0])
            right = set().union(*[I.get(U[k + j], E) for j in range(1, w + 1) if k + j < len(U)])
            c = (left & right) - I.get(u, E)
            tot += len(c)
            hit += len(c & V[u])
        print(f"[4] 샌드위치 ±{w}: 후보 {tot:,}개, 정답 {hit:,}개, 정밀도 {hit / max(tot, 1):.4f}, "
              f"Recall 기여 상한 {hit / denom:.4f}")

    p_tr = rank[tr.user_id.to_numpy()]
    it = pd.DataFrame({"i": tr.item_id.to_numpy(), "p": p_tr})
    mx, mn = it.groupby("i").p.max(), it.groupby("i").p.min()
    pv, iv = rank[va.user_id.to_numpy()], va.item_id.to_numpy()
    ok = np.isin(iv, mx.index)
    pv, iv = pv[ok], iv[ok]
    MX, MN = mx.reindex(iv).to_numpy(), mn.reindex(iv).to_numpy()
    pr = rng.integers(0, len(rank), len(iv))
    print(f"[5] 정답 유저가 그 아이템 보유자 범위 안에 있는 비율 {np.mean((MN <= pv) & (pv <= MX)):.4f} "
          f"vs 무작위 유저 {np.mean((MN <= pr) & (pr <= MX)):.4f}")
    q = [.05, .25, .5, .75, .95]
    print("    보유자 범위 내 상대 위치 분위 — 정답:", np.round(np.quantile((pv - MN) / np.maximum(MX - MN, 1), q), 3),
          " 무작위:", np.round(np.quantile((pr - MN) / np.maximum(MX - MN, 1), q), 3))


if __name__ == "__main__":
    main()
