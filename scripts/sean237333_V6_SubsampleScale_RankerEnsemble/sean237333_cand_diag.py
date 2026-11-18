"""후보 생성 진단 (최상윤) — 기존 후보 밖 정답을 어떤 방법이 효율적으로 찾는가 (랭커 재학습 없이 후보 상한만).

B1 유저 × fold 42·1·2. 모든 점수는 그 fold의 관측 이력(tr)과 대회 제공 메타데이터·텍스트 임베딩만 사용.
각 방법의 점수에서 '이미 산 상품'과 '기존 후보(647개/유저)'를 빼고 상위 N개를 새 후보로 추가했을 때
  - 새로 후보에 들어오는 정답 수, 그중 비인기(구매 ≤50회) 정답 수
  - 효율 = 새 정답 / 추가 후보 1,000개 (참고: 기존 후보 전체의 정답 밀도)

    python .../sean237333_cand_diag.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup, split_b  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (42, 1, 2)
NS = (20, 50, 100, 200)
TAIL = 50
DEV = "cuda"
DAY_MS = 86_400_000


def norm_rows(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def method_scores(tr, users, M, E_st, E_lsa):
    """방법별 (유저 x 아이템) 점수 생성기. 큰 행렬은 GPU에서 배치로."""
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"], tr["item_id"])), shape=(N_USERS, N_ITEMS))
    X.data[:] = 1
    pop = np.asarray(X.sum(0)).ravel().astype(np.float32)
    Xu = torch.from_numpy(X[users].toarray()).to(DEV)
    popt = torch.from_numpy(np.maximum(pop, 1)).to(DEV)
    out = {"pop": popt.log().expand(len(users), -1).clone()}
    # 텍스트: 평균 임베딩 cosine / 이력 중 최대 cosine
    for name, E in (("st", E_st), ("lsa", E_lsa)):
        Et = torch.from_numpy(norm_rows(E).astype(np.float32)).to(DEV)
        U = Xu @ Et
        U = U / (U.norm(dim=1, keepdim=True) + 1e-9)
        out[f"{name}_mean"] = U @ Et.T
        S = Et @ Et.T
        mx = torch.empty((len(users), N_ITEMS), device=DEV)
        rows = [np.flatnonzero(r) for r in X[users].toarray()]
        for j, h in enumerate(rows):
            mx[j] = S[torch.from_numpy(h).to(DEV)].max(0).values
        out[f"{name}_max"] = mx
        del S
    # 아이템 KNN (co-occurrence cosine), 인기도 보정
    C = (X.T @ X).astype(np.float32).toarray()
    np.fill_diagonal(C, 0)
    Ct = torch.from_numpy(C).to(DEV)
    d = popt.sqrt()
    Ct = Ct / d[:, None] / d[None, :]
    sk = Xu @ Ct
    out["iknn"] = sk
    for b in (0.5, 1.0):
        out[f"iknn/pop^{b}"] = sk / popt ** b
    del Ct, C
    # 메타데이터: 같은 세부 카테고리(leaf)·브랜드(store) 이력 수, 비인기 우선 변형
    for key in ("leaf", "store"):
        a = M[key].astype(np.int64)
        valid = a >= 0
        nA = int(a[valid].max()) + 1
        Ai = sp.csr_matrix((np.ones(valid.sum(), np.float32), (np.flatnonzero(valid), a[valid])), shape=(N_ITEMS, nA))
        Uc = torch.from_numpy((X[users] @ Ai).toarray()).to(DEV)
        At = torch.from_numpy(Ai.toarray()).to(DEV)
        cnt = Uc @ At.T
        out[f"{key}"] = cnt + 1e-3 * popt.log()
        out[f"{key}·tail"] = cnt * (cnt > 0) / popt.sqrt()
        out[f"{key}×st_max"] = (cnt > 0) * (out["st_max"] + 1)
        del Uc, At
    # 시점: 유저 마지막 구매 ±30일에 팔린 상품 수 (/인기도^0.5 변형)
    day = (tr["timestamp"].to_numpy() // DAY_MS).astype(np.int64)
    d0 = day.min()
    T = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["item_id"], day - d0)), shape=(N_ITEMS, day.max() - d0 + 1))
    last = tr.groupby("user_id")["timestamp"].max().reindex(users).to_numpy() // DAY_MS - d0
    Tc = np.asarray(T.toarray().cumsum(1), np.float32)
    lo = np.clip(last - 30, 0, Tc.shape[1] - 1)
    hi = np.clip(last + 30, 0, Tc.shape[1] - 1)
    w = torch.from_numpy((Tc[:, hi] - Tc[:, lo]).T.copy()).to(DEV)
    out["time30"] = w
    out["time30/pop^0.5"] = w / popt.sqrt()
    out["time30×st_max"] = (w > 0) * (out["st_max"] + 1)
    del Tc
    return out, pop, Xu


def main():
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    E_lsa = M["lsa"].astype(np.float32)
    acc = {}
    base = {"n_gt": 0, "in_cand": 0, "n_cand": 0, "tail_gt": 0, "tail_in": 0}
    users = np.sort(B1)
    for o in FOLDS:
        tr, va = split_per_user(train, seed=o)
        va = va[va["user_id"].isin(users)]
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), users)]
        row = {u: j for j, u in enumerate(users)}
        Cm = torch.zeros((len(users), N_ITEMS), dtype=torch.bool, device=DEV)
        Cm[torch.from_numpy(FB["user_id"].map(row).to_numpy()).to(DEV),
           torch.from_numpy(FB["item_id"].to_numpy().astype(np.int64)).to(DEV)] = True
        G = torch.zeros_like(Cm)
        G[torch.from_numpy(va["user_id"].map(row).to_numpy()).to(DEV),
          torch.from_numpy(va["item_id"].to_numpy().astype(np.int64)).to(DEV)] = True
        S, pop, Xu = method_scores(tr, users, M, E_st, E_lsa)
        tail = torch.from_numpy(pop <= TAIL).to(DEV)
        base["n_gt"] += int(G.sum())
        base["in_cand"] += int((G & Cm).sum())
        base["n_cand"] += int(Cm.sum())
        base["tail_gt"] += int((G & tail).sum())
        base["tail_in"] += int((G & Cm & tail).sum())
        block = Cm | (Xu > 0)
        for name, sc in S.items():
            sc = sc.masked_fill(block, -torch.inf)
            top = torch.topk(sc, max(NS), dim=1).indices
            g = torch.gather(G, 1, top)
            tl = tail[top] & g
            valid = torch.isfinite(torch.gather(sc, 1, top))
            for n in NS:
                a = acc.setdefault((name, n), [0, 0, 0])
                a[0] += int(g[:, :n].sum())
                a[1] += int(tl[:, :n].sum())
                a[2] += int(valid[:, :n].sum())
        log(f"fold {o} 완료 ({time.time() - t0:.0f}s)")
        del S, Cm, G, Xu
        torch.cuda.empty_cache()
    log(f"== 기준: 정답 {base['n_gt']:,}개, 기존 후보 안 {base['in_cand']:,}개 (후보 Recall {base['in_cand'] / base['n_gt']:.4f}), "
        f"후보 {base['n_cand']:,}개 → 정답 밀도 {base['in_cand'] / base['n_cand'] * 1000:.2f}/1,000 | "
        f"비인기 정답 {base['tail_gt']:,}개 중 후보 안 {base['tail_in']:,}개")
    out = []
    for (name, n), (g, tl, v) in acc.items():
        out.append({"method": name, "N": n, "new_gt": g, "new_tail_gt": tl, "added": v,
                    "per_1000": g / max(v, 1) * 1000, "cand_recall_gain": g / base["n_gt"]})
    D = pd.DataFrame(out).sort_values(["N", "new_gt"], ascending=[True, False])
    pd.set_option("display.width", 200)
    log("\n" + D.round(4).to_string(index=False))
    D.to_csv(OUTPUT_DIR / "sean237333_cand_diag.csv", index=False, encoding="utf-8-sig")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
