"""팀 앙상블: 상위 100 점수의 유저별 z점수 결합 (최상윤) — 실험 27·27b 근거.

입력은 gnoesj_ens_top100.py와 같은 상위 100 파일(user_id, item_id, rank, 점수 열). 결합만 RRF 대신 점수로 한다.
  1) 시스템 s마다 점수 x를 로짓으로 바꾼다 (0~1 범위 확률이면 log(p/(1−p)), 아니면 그대로).
  2) 유저마다 그 시스템 상위 D개(기본 100)로 평균·표준편차를 구해 z화.
  3) 목록 밖 상품 z = (그 유저 목록의 최저 z) − MARGIN.
  4) 결합 점수 = Σ w_s · z_s, 후보 = 각 시스템 상위 50의 합집합, 이미 산 상품 제외 → 상위 20.
로컬 근거 (B1 × fold 6개, V10의 세 랭커를 대리 시스템으로): 상위 100 z 결합이 상위 100 RRF보다 세 짝 모두 같거나 높음
(+0.19% / +0.60% (CI>0) / +0.01%), 상위 20 RRF(팀 최고 방식)보다 +0.97% (CI>0) / +0.44% / −0.11%.

    python .../sean237333_ens_ztop100.py --sys V12_top100.csv.gz:1 --sys v3_top100.csv.gz:1 \
        --score-col V12_top100.csv.gz=score --ref 1121_1251_kwonyeonghun_V12_ens_v3w1_rrf60.csv --name ens_z_v12v3
점수 열은 기본으로 'score', 없으면 'final_score'·'pred' 순으로 찾는다. 다르면 --score-col 파일이름=열이름.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

DEPTH, MARGIN, CAND = 100, 0.5, 50
SCORE_COLS = ("score", "final_score", "pred")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def to_logit(x: np.ndarray) -> np.ndarray:
    if np.nanmin(x) >= 0 and np.nanmax(x) <= 1:
        x = np.clip(x, 1e-7, 1 - 1e-7)
        return np.log(x / (1 - x))
    return x


def load_scored(path: Path, col: str | None) -> pd.DataFrame:
    """→ user_id, item_id, rank, z (유저 안 상위 DEPTH 기준 z, 같은 파일의 rank 순서 유지)."""
    df = pd.read_csv(path)
    col = col or next((c for c in SCORE_COLS if c in df.columns), None)
    if col is None or "rank" not in df.columns:
        raise ValueError(f"{path.name}: rank·점수 열이 필요함 (열: {list(df.columns)})")
    df = df[df["rank"] <= DEPTH].copy()
    x = to_logit(df[col].to_numpy(np.float64))
    df["x"] = x
    mu = df.groupby("user_id")["x"].transform("mean").to_numpy()
    sd = df.groupby("user_id")["x"].transform("std", ddof=0).to_numpy()
    df["z"] = (x - mu) / (sd + 1e-12)
    # 순위와 점수 순서가 어긋나면 점수가 아니라 다른 값을 고른 것 — 바로 알린다
    bad = (df.sort_values(["user_id", "rank"]).groupby("user_id")["z"].diff() > 1e-9).mean()
    if bad > 0.01:
        raise ValueError(f"{path.name}: '{col}' 열이 rank 순서와 {bad * 100:.1f}% 어긋남 — 점수 열을 확인할 것")
    log(f"{path.name}: 점수 열 '{col}', 유저 {df.user_id.nunique():,}, 유저당 {len(df) / df.user_id.nunique():.0f}개")
    return df[["user_id", "item_id", "rank", "z"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sys", action="append", required=True, help="경로:가중치 (생략 시 1)")
    ap.add_argument("--score-col", action="append", default=[], help="파일이름=점수열")
    ap.add_argument("--ref", action="append", default=[], help="비교할 제출 CSV")
    ap.add_argument("--name", default="ens_ztop100")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    cols = dict(s.split("=", 1) for s in a.score_col)

    systems = []
    for s in a.sys:
        head, _, tail = s.rpartition(":")
        path, w = (head, tail) if head and tail.replace(".", "", 1).isdigit() else (s, "1")
        p = Path(path)
        systems.append((p.name, float(w), load_scored(p, cols.get(p.name))))

    test_users = [int(x) for x in load_test_users()]
    seen = user_item_sets(load_train())
    tables = []
    for name, w, df in systems:
        zmin = df.groupby("user_id")["z"].min()
        tables.append((name, w, df.set_index(["user_id", "item_id"])["z"], zmin, df))
    cand = pd.concat([df[df["rank"] <= CAND][["user_id", "item_id"]] for _, _, _, _, df in tables]).drop_duplicates()
    score = np.zeros(len(cand))
    key = pd.MultiIndex.from_frame(cand)
    for name, w, z, zmin, _ in tables:
        zz = z.reindex(key).to_numpy()
        fill = zmin.reindex(cand["user_id"]).to_numpy() - MARGIN
        score += w * np.where(np.isnan(zz), fill, zz)
    first = tables[0][4].set_index(["user_id", "item_id"])["rank"].reindex(key).fillna(10**6).to_numpy()
    cand = cand.assign(score=score - 1e-9 * first)
    keep = np.fromiter((it not in seen.get(us, ()) for us, it in zip(cand.user_id, cand.item_id)), bool, len(cand))
    cand = cand[keep].sort_values(["user_id", "score"], ascending=[True, False], kind="stable")
    recs = {int(u): g.item_id.tolist()[:K] for u, g in cand.groupby("user_id")}
    short = [u for u in test_users if len(recs.get(u, [])) < K]
    if short:
        raise ValueError(f"추천이 {K}개 미만인 유저 {len(short)}명")

    for name, _, _, _, df in tables:
        top = {int(u): set(g.item_id.tolist()[:K]) for u, g in df.sort_values(["user_id", "rank"]).groupby("user_id")}
        log(f"결과가 {name} 상위 20과 다른 상품: 유저당 {np.mean([K - len(set(recs[u]) & top.get(u, set())) for u in test_users]):.2f}개")
    for ref in a.ref:
        sub = pd.read_csv(ref)
        rf = {int(x): set(int(t) for t in b.split()) for x, b in zip(sub.user_id, sub.item_id)}
        log(f"결과가 {Path(ref).name}과 다른 상품: 유저당 {np.mean([K - len(set(recs[u]) & rf.get(u, set())) for u in test_users]):.2f}개")
    if not a.dry:
        path = save_submission(recs, load_test_users(), f"sean237333_{a.name}", seen=seen)
        log(f"저장: {path}")


if __name__ == "__main__":
    main()
