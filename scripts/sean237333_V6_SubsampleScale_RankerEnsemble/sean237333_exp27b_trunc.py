"""실험 27b (최상윤) — 상위 D개 점수만 있을 때의 점수 결합 vs RRF. 학습 없음.

실험 27: 전체 후보 점수로 섞으면(z 평균·점수 평균) 상위 20 RRF보다 세 짝 모두 같거나 높았다.
그런데 팀원 시스템은 유저별 상위 100의 점수만 내보낸다 (박준영 v3 top100, 권영훈 V12 top100, 내 V10 top100).
여기서는 그 조건을 재현한다: 시스템마다 유저별 상위 D개 점수만 남기고, 목록 밖 상품은 점수를 채워 넣는다.

  - 잘린 z 평균 (D, m): 시스템 s의 유저 상위 D개 로짓으로 평균·표준편차를 구해 z화.
                        목록 밖 상품 z = (그 유저 목록의 최저 z) − m.  후보 = 각 시스템 상위 min(D, 50)의 합집합.
  - 비교: RRF D20 k60 (팀 최고 방식), RRF D100 k60 (최재성 26단계), 전체 점수 z 평균 (상한 참고).
평가: B1 × fold 6개, paired bootstrap. 대리 시스템과 한계는 실험 27과 같다.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sean237333_exp27_fusion import (CAND_MAX, FOLDS, PAIRS, PDIR, SYSTEMS, log, logit, paired,  # noqa: E402
                                     rrf, user_z)
from sean237333_local import hits, setup, split_b, user_rank  # noqa: E402

from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

TRUNC = ((20, 0.0), (20, 0.5), (100, 0.0), (100, 0.5), (100, 1.0))


def trunc_z(u: np.ndarray, x: np.ndarray, r: np.ndarray, depth: int, margin: float) -> np.ndarray:
    """상위 depth개로만 z화, 목록 밖은 (유저 최저 z − margin)."""
    keep = r <= depth
    _, inv = np.unique(u, return_inverse=True)
    n = np.bincount(inv, keep.astype(np.float64))
    mu = np.bincount(inv, np.where(keep, x, 0.0)) / n
    var = np.bincount(inv, np.where(keep, (x - mu[inv]) ** 2, 0.0)) / n
    z = (x - mu[inv]) / np.sqrt(var[inv] + 1e-12)
    zmin = np.full(len(n), np.inf)
    np.minimum.at(zmin, inv[keep], z[keep])
    return np.where(keep, z, zmin[inv] - margin)


def methods_for(u: np.ndarray, P: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    L = {s: logit(P[s]) for s in P}
    R = {s: user_rank(u, P[s]) for s in P}
    out = {}
    for a, b in PAIRS:
        tag = f"{a}+{b}"
        out[f"{tag} RRF D20 k60"] = rrf([R[a], R[b]], 20, 60)
        out[f"{tag} RRF D100 k60"] = rrf([R[a], R[b]], 100, 60)
        out[f"{tag} 전체 z평균"] = user_z(u, L[a]) + user_z(u, L[b])
        for d, m in TRUNC:
            cand = (R[a] <= min(d, CAND_MAX)) | (R[b] <= min(d, CAND_MAX))
            s = trunc_z(u, L[a], R[a], d, m) + trunc_z(u, L[b], R[b], d, m) - 1e-9 * R[a]
            out[f"{tag} 잘린z D{d} m{m:g}"] = np.where(cand, s, -np.inf)
    return out


def main() -> None:
    t0 = time.time()
    _, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train_df = load_train()
    tot: dict[str, np.ndarray] = {}
    den = np.zeros(len(B1))
    for o in FOLDS:
        z = np.load(PDIR / f"keys_o{o}.npz")
        u, i = z["u"], z["i"]
        P = {s: np.load(PDIR / f"o{o}_{f}.npy").astype(np.float64) for s, f in SYSTEMS.items()}
        gt = gt_from_df(split_per_user(train_df, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), 20) for x in B1], np.float64)
        for name, score in methods_for(u, P).items():
            tot[name] = tot.get(name, 0) + hits(u, i, score, gt1, B1)
        log(f"fold {o} 완료 ({time.time() - t0:.0f}s)")
    for a, b in PAIRS:
        tag = f"{a}+{b}"
        log(f"== {tag}: " + ", ".join(f"{n[len(tag) + 1:]} {tot[n].sum() / den.sum():.5f}" for n in tot if n.startswith(tag)))
        base = tot[f"{tag} RRF D20 k60"]
        for d, m in TRUNC:
            paired(f"{tag} 잘린z D{d} m{m:g} − RRF D20 k60", tot[f"{tag} 잘린z D{d} m{m:g}"], base, den)
        paired(f"{tag} 잘린z D100 m0.5 − RRF D100 k60", tot[f"{tag} 잘린z D100 m0.5"], tot[f"{tag} RRF D100 k60"], den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
