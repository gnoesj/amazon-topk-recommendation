"""실험 1단계 — 담당: gnoesj (최재성)

C3: 이력 유사도(cosine)로 가중한 순서 이웃 카운트
C4: 순서 이웃 프로필(상위 50 아이템)을 RP3β로 전파
A1: 목적함수가 다른 랭커(binary / lambdarank / xendcg / 큰 트리)를 유저 안 순위 평균으로 섞기
A3: LightGBM 하이퍼파라미터 랜덤 탐색
→ 가장 좋은 구성이 v4보다 THRESH 이상 좋으면 제출 파일 생성

    python scripts/gnoesj_exp_phase1.py
"""
import time

import numpy as np
import scipy.sparse as sp
from gnoesj_exp_harness import THRESH, Bench, add_rank, gather, log, record, to_X
from gnoesj_features import _neighbor_matrix, load_block_rank
from gnoesj_rp3b import RP3b

from src.config import N_USERS

rank = load_block_rank()
order = np.argsort(rank)
C3 = ["ord_sim30", "ord_sim300", "r_ord_sim30", "r_ord_sim300"]
C4 = ["ord_prp3", "r_ord_prp3"]


def sim_neighbor(X, w):
    """±w 순서 이웃 행렬, 값 = 두 유저 이력의 cosine (겹치는 아이템이 없으면 0)."""
    deg = np.asarray(X.sum(1)).ravel() + 1e-9
    rows, cols, vals = [], [], []
    for off in range(1, w + 1):
        a, b = order[:-off], order[off:]
        dot = np.asarray(X[a].multiply(X[b]).sum(1)).ravel()
        s = (dot / np.sqrt(deg[a] * deg[b])).astype(np.float32)
        ok = s > 0
        rows += [a[ok], b[ok]]
        cols += [b[ok], a[ok]]
        vals += [s[ok], s[ok]]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N_USERS, N_USERS))


def top_rows(P, k):
    """행마다 상위 k개 값만 남긴다."""
    P = P.tocsr()
    rows, cols, vals = [], [], []
    for r in range(P.shape[0]):
        s, e = P.indptr[r], P.indptr[r + 1]
        d, idx = P.data[s:e], P.indices[s:e]
        if e - s > k:
            keep = np.argpartition(-d, k)[:k]
            d, idx = d[keep], idx[keep]
        rows.append(np.full(len(d), r))
        cols.append(idx)
        vals.append(d)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=P.shape)


def add(F, tr):
    t = time.time()
    X = to_X(tr)
    for w in (30, 300):
        N = sim_neighbor(X, w)
        F[f"ord_sim{w}"] = gather(F, lambda ub: (N[ub] @ X).toarray())
    W = RP3b(X).weights(0.4, 0.3)
    P = (_neighbor_matrix(rank, 30, weighted=True) @ X).tocsr()
    P = top_rows(sp.diags(1 / (np.asarray(P.sum(1)).ravel() + 1e-9)) @ P, 50)
    F["ord_prp3"] = gather(F, lambda ub: (P[ub] @ W).toarray())
    for c in ("ord_sim30", "ord_sim300", "ord_prp3"):
        add_rank(F, c)
    log(f"  C3/C4 feature ({time.time() - t:.0f}s)")
    return F


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-c", action="store_true", help="C3/C4 생략 (11/15 결과: 노이즈 이내 → 기준 feature 유지)")
    args = ap.parse_args()
    B = Bench(None if args.skip_c else add)
    base = [c for c in B.base if c not in C3 + C4]
    r0 = B.run("v4 (기준)", base)
    best = r0
    if not args.skip_c:
        log("정답/비정답 평균:\n" + B.FB.groupby("y")[C3 + C4].mean().round(4).T.to_string())
        cands = [r0,
                 B.run("+ C3 유사도 가중 이웃", base + C3),
                 B.run("+ C4 이웃 프로필 RP3β", base + C4),
                 B.run("+ C3 + C4", base + C3 + C4)]
        best = max(cands, key=lambda r: r["r"])
    feats = best["feats"] if best["r"] - r0["r"] >= THRESH else base
    log(f"feature 결정: {'기준 유지' if feats is base else best['name']}")

    # ── A3 하이퍼파라미터 ──
    rng = np.random.default_rng(0)
    space = dict(num_leaves=[31, 63, 127, 255], min_child_samples=[50, 100, 300, 1000],
                 feature_fraction=[0.5, 0.7, 0.9], lambda_l2=[0.0, 1.0, 10.0], learning_rate=[0.02, 0.03, 0.05])
    bin0 = best if feats is best["feats"] else r0
    tuned = [bin0]
    for k in range(16):
        p = {key: v[int(rng.integers(len(v)))] for key, v in space.items()}  # 리스트 원소 그대로 (int/float 유지)
        tuned.append(B.run(f"A3 #{k:02d} {p}", feats, p))
    bin_best = max(tuned, key=lambda r: r["r"])

    # ── A1 목적함수 다른 랭커 섞기 ──
    others = [B.run("A1 lambdarank", feats, dict(objective="lambdarank")),
              B.run("A1 xendcg", feats, dict(objective="rank_xendcg")),
              B.run("A1 binary 큰 트리", feats, dict(num_leaves=255, min_child_samples=100, learning_rate=0.02))]
    second = sorted(tuned, key=lambda r: -r["r"])[1]
    combos = {"binary + lambdarank": [bin_best, others[0]],
              "binary + xendcg": [bin_best, others[1]],
              "binary + 큰 트리": [bin_best, others[2]],
              "binary + 튜닝 2위": [bin_best, second],
              "전부": [bin_best, second] + others}
    blends = []
    for name, runs in combos.items():
        r = B.blend_score([x["pred"] for x in runs])
        log(f"A1 블렌드 {name:<36} Recall@20={r:.5f}")
        record(name=f"A1 블렌드 {name}", recall=round(r, 5), parts=[x["name"] for x in runs])
        blends.append((r, name, runs))

    # ── 최종 선택 → 제출 파일 ──
    options = [(bin_best["r"], bin_best["name"], [bin_best])] + blends
    r_best, name, runs = max(options, key=lambda o: o[0])
    log(f"1단계 최고: {name} {r_best:.5f} (기준 {r0['r']:.5f}, {r_best / r0['r'] - 1:+.1%})")
    if r_best - r0["r"] >= THRESH:
        B.make_submission("gnoesj_exp_p1", runs)
    else:
        log("기준 대비 노이즈 이내 → 제출 파일 만들지 않음")


if __name__ == "__main__":
    main()
