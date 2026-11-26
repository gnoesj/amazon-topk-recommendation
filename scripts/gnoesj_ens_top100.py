"""팀 앙상블: 여러 시스템의 유저별 상위 N 순위를 순위 역수 결합(RRF)으로 섞기 — 담당: gnoesj (최재성)

권영훈 V11·V12의 RRF(ens12.py)와 같은 식: 점수(u, i) = Σ_s w_s / (k + 순위_s(u, i)), k = 60.
다른 점: 짝 시스템의 순위를 제출 목록(상위 20)이 아니라 상위 100까지 쓴다(박준영 v3 top100 내보내기).
  - 시스템 s의 목록에 없는 상품은 순위 = MISS_RATIO × (그 목록 길이)  (ens12의 "상위 20에 없으면 30"과 같은 1.5배)
  - 후보 = 각 시스템 상위 CAND개의 합집합 (두 목록 모두 21위인 상품이 한쪽 1위 상품을 이길 수 있어 20보다 넓게)
입력 형식 (확장자로 판단):
  - .csv / .csv.gz 에 rank 열이 있으면: user_id, item_id, rank (상위 100 내보내기)
  - 제출 CSV (user_id, item_id="공백으로 구분한 20개"): 순위 1~20
  - .pkl: {user_id: {item_id: rank}} (V13 mix13.py의 v13_ranks100.pkl)

    python scripts/gnoesj_ens_top100.py --sys V12_top100.csv.gz:1 --sys 1125_2324_zobbo0408_v3_top100.csv.gz:1 \
        --ref <비교할 제출 CSV ...> --name ens_v12v3_top100
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

KK, MISS_RATIO, CAND = 60, 1.5, 50


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_ranks(path):
    """→ {user: [item, ...]} (순위 순서)."""
    p = Path(path)
    if p.suffix == ".pkl":
        d = pd.read_pickle(p)
        return {int(u): [int(i) for i in sorted(r, key=r.get)] for u, r in d.items()}
    df = pd.read_csv(p)
    if "rank" in df.columns:
        df = df.sort_values(["user_id", "rank"], kind="stable")
        return {int(u): g.to_numpy().tolist() for u, g in df.groupby("user_id").item_id}
    return {int(a): [int(x) for x in str(b).split()] for a, b in zip(df.user_id, df.item_id)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sys", action="append", required=True, help="경로:가중치 (가중치 생략 시 1)")
    ap.add_argument("--ref", action="append", default=[], help="결과와 비교할 제출 CSV (예: 팀 최고 0.08567)")
    ap.add_argument("--name", default="ens_top100")
    ap.add_argument("--k", type=float, default=KK)
    ap.add_argument("--dry", action="store_true", help="제출 파일을 저장하지 않고 비교만")
    a = ap.parse_args()

    systems = []
    for s in a.sys:
        head, _, tail = s.rpartition(":")   # Windows 경로의 "C:"와 구분: 마지막 ":" 뒤가 숫자일 때만 가중치
        path, w = (head, tail) if head and tail.replace(".", "", 1).isdigit() else (s, "1")
        R = load_ranks(path)
        depth = int(np.median([len(v) for v in R.values()]))
        systems.append((Path(path).name, float(w), R, depth))
        log(f"{Path(path).name}: 가중치 {w}, 유저 {len(R):,}, 목록 길이 {depth} (없으면 순위 {MISS_RATIO * depth:g})")

    tu = [int(u) for u in load_test_users()]
    seen = user_item_sets(load_train())
    for n1, _, R1, _ in systems:
        for n2, _, R2, _ in systems:
            if n1 < n2:
                ov = np.mean([len(set(R1.get(u, [])[:K]) & set(R2.get(u, [])[:K])) for u in tu])
                log(f"상위 20 겹침 {n1} × {n2}: 유저당 {ov:.2f}/20")

    recs = {}
    for u in tu:
        rk = [({it: r + 1 for r, it in enumerate(R.get(u, []))}, w, MISS_RATIO * depth) for _, w, R, depth in systems]
        cand = set().union(*[R.get(u, [])[:CAND] for _, _, R, _ in systems])
        cand -= seen.get(u, set())
        score = {it: sum(w / (a.k + r.get(it, miss)) for r, w, miss in rk) for it in cand}
        # 동점이면 첫 번째 시스템 순위가 높은 쪽
        recs[u] = sorted(cand, key=lambda it: (-score[it], rk[0][0].get(it, 10**6)))[:K]

    for name, _, R, _ in systems:
        log(f"결과가 {name} 상위 20과 다른 상품: 유저당 {np.mean([K - len(set(recs[u]) & set(R.get(u, [])[:K])) for u in tu]):.2f}개")
    for ref in a.ref:
        Rf = load_ranks(ref)
        log(f"결과가 {Path(ref).name}과 다른 상품: 유저당 {np.mean([K - len(set(recs[u]) & set(Rf.get(u, []))) for u in tu]):.2f}개")
    if not a.dry:
        path = save_submission(recs, load_test_users(), f"gnoesj_{a.name}", seen=seen)
        log(f"저장: {path}")


if __name__ == "__main__":
    main()
