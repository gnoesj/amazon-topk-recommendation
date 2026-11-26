"""박준영 v3 상위 100을 원래 제출 v3(LB 0.08490) 순서에 맞추기 (최상윤) — 점수 결합(sean237333_ens_ztop100.py) 입력용.

배경: 박준영의 v3 상위 100 파일(재추론)은 상위 20이 원래 제출 v3와 유저당 약 2개 다르다.
  - 순위: 1~20위 = 원래 제출 v3 순서, 21~100위 = 재추론 파일에서 원래 20개를 뺀 나머지 순서 (최재성 26단계와 같은 방식).
  - 점수: 그 유저의 재추론 점수(final_score) 100개를 큰 순서대로 이 순위에 배정 → 원래 순서를 지키면서 v3 점수 분포 유지.
    점수가 100개보다 적은 유저(재추론에 점수 없는 행)는 최저 점수로 채운다.
검사: 유저당 100개, 중복·이미 산 상품 없음. 원래 v3 20개 중 재추론 상위 100 안 평균 19.89개(최재성 기록과 같음).

    python .../sean237333_v3_anchor_top100.py <원래 v3 제출 CSV> <v3 상위 100 csv.gz> <출력 csv.gz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import load_train, user_item_sets  # noqa: E402

TOP = 100


def main() -> None:
    orig_csv, top100, out = sys.argv[1:4]
    seen = user_item_sets(load_train())
    s = pd.read_csv(orig_csv)
    orig = {int(a): [int(x) for x in b.split()] for a, b in zip(s.user_id, s.item_id)}
    b = pd.read_csv(top100).sort_values(["user_id", "rank"])
    rows, inside, padded = [], [], 0
    for u, g in b.groupby("user_id"):
        u = int(u)
        first = orig[u]
        inside.append(len(set(first) & set(g.item_id)))
        rest = [int(i) for i in g.item_id if int(i) not in set(first)]
        items = (first + rest)[:TOP]
        sc = np.sort(g.final_score.dropna().to_numpy())[::-1]
        if len(sc) < TOP:
            padded += 1
            sc = np.r_[sc, np.full(TOP - len(sc), sc[-1])]
        rows += [(u, it, r + 1, float(sc[r])) for r, it in enumerate(items)]
    T = pd.DataFrame(rows, columns=["user_id", "item_id", "rank", "score"])
    assert T.groupby("user_id").size().eq(TOP).all(), "유저당 100개가 아님"
    assert not T.duplicated(["user_id", "item_id"]).any(), "중복 상품"
    assert not any(it in seen.get(u, ()) for u, it in zip(T.user_id, T.item_id)), "이미 산 상품 포함"
    T.to_csv(out, index=False, float_format="%.6g")
    print(f"원래 v3 20개 중 재추론 상위 100 안: 평균 {np.mean(inside):.2f}개, 점수 채운 유저 {padded}명 → {out}")


if __name__ == "__main__":
    main()
