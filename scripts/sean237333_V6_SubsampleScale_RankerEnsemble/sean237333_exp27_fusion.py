"""실험 27 (최상윤) — 팀 앙상블 결합 방식의 로컬 검증. 학습 없음, 저장된 예측만 사용.

질문: 팀 최고(0.08567)는 두 시스템의 상위 20 순위를 RRF(k=60)로 섞은 것이다. 지금 팀은
  (1) 상위 100 순위까지 쓰는 RRF(최재성 26단계, 11/27 제출 예정), (2) V13 + v3 최종 앙상블을 준비 중이다.
  어떤 결합이 나은지는 지금까지 LB로만 판단했다. 여기서는 내 로컬 예측으로 같은 결합 규칙을 B1 정답에 대해 비교한다.

대리 시스템: V10 구성의 세 랭커 — XGBoost('all'), 신경망(mlpXall), CatBoost(catAll).
  같은 후보·feature 위의 다른 모델이라 팀 시스템(V12 vs v3: 후보·feature까지 다름)보다 서로 비슷하다는 한계가 있다.
  그래서 세 짝을 모두 보고, 결론이 짝마다 같은 방향일 때만 팀 앙상블에 옮긴다.

결합 방식 (팀 스크립트 gnoesj_ens_top100.py / ens12.py와 같은 규칙)
  - RRF(D, k): 점수 = Σ_s w_s / (k + r_s), r_s는 시스템 s의 유저 안 순위. r_s > D(목록 밖)이면 r_s = 1.5·D.
               후보 = 각 시스템 상위 min(D, 50)의 합집합. 동점은 첫 시스템 순위로.
  - 점수 평균: 확률(보정 후) 가중 평균 — V10의 0.6·XGB + 0.4·MLP와 같은 방식.
  - z 평균: 유저 안에서 각 시스템 로짓을 표준화한 뒤 평균.

평가: B1 × fold 42·1·2 + 독립 3·4·5 (실험 23~25와 같음), 같은 유저끼리 paired bootstrap.
기준: 'RRF 상위 20, k=60' (팀 최고 파일을 만든 방식).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sean237333_exp24_sys3mlp as X24  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import hits, setup, split_b, user_rank  # noqa: E402

from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

PDIR = X24.PDIR
FOLDS = (42, 1, 2, 3, 4, 5)
SYSTEMS = {"xgb": "all", "mlp": "mlpXall", "cat": "catAll"}
PAIRS = (("xgb", "mlp"), ("xgb", "cat"), ("mlp", "cat"))
DEPTHS = (20, 50, 100)
KS = (10, 30, 60, 100)
MISS_RATIO, CAND_MAX = 1.5, 50


def rrf(ranks: list[np.ndarray], depth: int, k: float, weights: list[float] | None = None) -> np.ndarray:
    """팀 RRF 규칙. 후보 밖 행은 -inf, 동점은 첫 시스템 순위로 깬다."""
    weights = weights or [1.0] * len(ranks)
    miss = MISS_RATIO * depth
    score = sum(w / (k + np.where(r <= depth, r, miss)) for r, w in zip(ranks, weights))
    cand = np.zeros(len(ranks[0]), bool)
    for r in ranks:
        cand |= r <= min(depth, CAND_MAX)
    score = score - 1e-9 * ranks[0]
    return np.where(cand, score, -np.inf)


def user_z(u: np.ndarray, x: np.ndarray) -> np.ndarray:
    """유저 안 표준화 (정렬된 u 가정 없이 bincount로 계산)."""
    _, inv, cnt = np.unique(u, return_inverse=True, return_counts=True)
    mu = np.bincount(inv, x) / cnt
    var = np.bincount(inv, (x - mu[inv]) ** 2) / cnt
    return (x - mu[inv]) / np.sqrt(var[inv] + 1e-12)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def methods_for(u: np.ndarray, P: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """비교할 모든 결합의 점수 벡터."""
    R = {s: user_rank(u, P[s]) for s in P}
    out = {f"{s} 단독": P[s] for s in P}
    for a, b in PAIRS:
        tag = f"{a}+{b}"
        out[f"{tag} 점수평균"] = 0.5 * P[a] + 0.5 * P[b]
        out[f"{tag} z평균"] = user_z(u, logit(P[a])) + user_z(u, logit(P[b]))
        for d in DEPTHS:
            for k in KS:
                out[f"{tag} RRF D{d} k{k}"] = rrf([R[a], R[b]], d, k)
    out["V10 구성 0.6xgb+0.4mlp"] = 0.6 * P["xgb"] + 0.4 * P["mlp"]
    for d in DEPTHS:
        out[f"xgb+mlp+cat RRF D{d} k60"] = rrf([R["xgb"], R["mlp"], R["cat"]], d, 60)
    return out


def main() -> None:
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train_df = load_train()
    tot: dict[str, np.ndarray] = {}
    den = np.zeros(len(B1))
    for o in FOLDS:
        t = time.time()
        z = np.load(PDIR / f"keys_o{o}.npz")
        u, i = z["u"], z["i"]
        P = {s: np.load(PDIR / f"o{o}_{f}.npy").astype(np.float64) for s, f in SYSTEMS.items()}
        assert all(len(p) == len(u) for p in P.values()), "예측 길이와 키 길이가 다름"
        gt = gt_from_df(split_per_user(train_df, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), 20) for x in B1], np.float64)
        for name, score in methods_for(u, P).items():
            tot[name] = tot.get(name, 0) + hits(u, i, score, gt1, B1)
        log(f"fold {o}: {len(u):,}행, 결합 {len(tot)}종 ({time.time() - t:.0f}s)")

    log("== B1 × fold 6개 Recall@20")
    for name in sorted(tot, key=lambda n: -tot[n].sum()):
        log(f"  {tot[name].sum() / den.sum():.5f}  {name}")

    log("== 짝별: 기준(RRF 상위 20, k=60) 대비")
    for a, b in PAIRS:
        tag = f"{a}+{b}"
        base = tot[f"{tag} RRF D20 k60"]
        for name in (f"{tag} RRF D50 k60", f"{tag} RRF D100 k60", f"{tag} RRF D100 k10",
                     f"{tag} RRF D100 k30", f"{tag} 점수평균", f"{tag} z평균"):
            paired(f"{name} − RRF D20 k60", tot[name], base, den)
    base3 = tot["xgb+mlp+cat RRF D20 k60"]
    for d in (50, 100):
        paired(f"3자 RRF D{d} − 3자 RRF D20 (k60)", tot[f"xgb+mlp+cat RRF D{d} k60"], base3, den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
