"""비인기 상품에서 옷 정보(이미지·텍스트 유사도)의 효과 측정 — V8 설계 전 가벼운 측정.

대상: fold 42의 B 유저 (V6 로컬 검증과 같은 유저·같은 후보·같은 V6 예측, outputs/V6_local/ 필요)
상품 인기 = fold 42 학습 부분(tr)에서의 구매 수, 비인기 = 50회 미만
유사도 = 유저 이력(tr) 상품들과의 코사인 유사도 중 최대값. 텍스트 = bge-small 상품명 임베딩, 이미지 = FashionCLIP
  (1) 후보 확대: 기존 후보·이미 본 상품 밖의 비인기 상품을 유사도 순으로 유저당 N개 추가 → 새로 잡히는 정답
  (2) 순위 구분력: 기존 후보 중 비인기 상품에서 정답 vs 오답 AUC (V6 점수만 / + 텍스트 / + 이미지 / + 둘 다)
  (3) 다시 정렬: V6 점수(로짓) + β·유사도(표준화)로 top-20을 다시 골라 Recall@20 변화. β는 유저 절반에서 고르고 나머지 절반에서 평가

    python scripts/VX_FashionCLIP_ImageSimilarity/analysis/tail_probe.py
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import images  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

TAIL = 50
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:5.0f}s] {m}")


# ── 데이터: V6 로컬 검증과 같은 B 유저·후보·예측 ──
train = load_train()
tr, va = split_per_user(train, seed=SEED)
pop = np.bincount(tr["item_id"].to_numpy(), minlength=N_ITEMS)
users = np.array(sorted(va["user_id"].unique()))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
row = np.full(users.max() + 1, -1)
row[usB] = np.arange(len(usB))
nU = len(usB)
vaB = va[np.isin(va["user_id"].to_numpy(), usB)]
den = np.minimum(np.bincount(row[vaB["user_id"].to_numpy()], minlength=nU), K).astype(float)
D = OUTPUT_DIR / "V6_local"
cu, ci = np.load(D / "ob_ui.npy")
pred = 0.7 * (np.load(D / "pred_xgb_s42.npy") + np.load(D / "pred_xgb_s43.npy")) / 2 \
    + 0.3 * (np.load(D / "pred_cat_s42.npy") + np.load(D / "pred_cat_s43.npy")) / 2
cr = row[cu]
gt_key = set((row[vaB["user_id"].to_numpy()] * N_ITEMS + vaB["item_id"].to_numpy()).tolist())
is_gt = np.fromiter(((r * N_ITEMS + i) in gt_key for r, i in zip(cr.tolist(), ci.tolist())), bool, len(cr))
log(f"B 유저 {nU:,}명, 정답 {len(vaB):,}개, 후보 {len(cr):,}행 (V6 혼합 예측)")

# ── 유사도 행렬 (유저 x 상품, 이력과의 최대 코사인) ──
def unit(E):
    E = np.asarray(E, np.float32)
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(n > 0, n, 1)


emb = {"텍스트": unit(np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy")), "이미지": unit(images.embed("fclip"))}
hist = tr[np.isin(tr["user_id"].to_numpy(), usB)]
hist_items = hist.groupby("user_id")["item_id"].apply(np.array)
S = {}
for name, E in emb.items():
    Et = torch.tensor(E, device=dev, dtype=torch.float16)
    M = torch.empty((nU, N_ITEMS), device=dev, dtype=torch.float16)
    for u_, its in hist_items.items():
        M[row[u_]] = (Et[torch.as_tensor(its, device=dev)] @ Et.T).max(0).values
    S[name] = M
    log(f"{name} 최대 유사도 행렬 {tuple(M.shape)}")

# 기존 후보·이미 본 상품 표시
excl = torch.zeros((nU, N_ITEMS), device=dev, dtype=torch.bool)
excl[torch.as_tensor(cr, device=dev), torch.as_tensor(ci, device=dev)] = True
excl[torch.as_tensor(row[hist["user_id"].to_numpy()], device=dev), torch.as_tensor(hist["item_id"].to_numpy(), device=dev)] = True
tail = torch.as_tensor(pop < TAIL, device=dev)
gtm = torch.zeros((nU, N_ITEMS), device=dev, dtype=torch.bool)
gtm[torch.as_tensor(row[vaB["user_id"].to_numpy()], device=dev), torch.as_tensor(vaB["item_id"].to_numpy(), device=dev)] = True

# 표준화 (유저 x 상품 전체에서 표본으로 평균·표준편차)
idx = torch.randint(0, nU * N_ITEMS, (2_000_000,), device=dev)
z = {}
for name, M in S.items():
    v = M.view(-1)[idx].float()
    z[name] = (v.mean().item(), v.std().item())
S["둘 다"] = ((S["텍스트"].float() - z["텍스트"][0]) / z["텍스트"][1] + (S["이미지"].float() - z["이미지"][0]) / z["이미지"][1]).half()

# ── (1) 후보 확대 ──
gt_tail = (gtm & tail).sum().item()
gt_tail_cov = (gtm & tail & excl).sum().item()
cand_tail = np.isin(ci, np.flatnonzero(pop < TAIL))
prec_old = is_gt[cand_tail].mean()
print("\n== (1) 후보 확대: 기존 후보 밖의 비인기 상품(구매 50회 미만)을 유사도 순으로 유저당 N개 추가")
print(f"  비인기 정답 {gt_tail:,}개 (전체 정답의 {gt_tail / len(vaB):.1%}) 중 기존 후보에 있는 것 {gt_tail_cov:,}개 ({gt_tail_cov / gt_tail:.1%})")
print(f"  기존 비인기 후보의 정답 비율(정밀도) {prec_old:.4%}  (유저당 비인기 후보 {cand_tail.sum() / nU:.0f}개)")
print(f"  {'방법':6s} {'N':>4s} {'새 정답':>7s} {'비인기 미포함 정답 중':>12s} {'정밀도':>9s} {'기존 대비':>8s} {'후보 상한 +':>10s}")
newgt = {}
for name in ("텍스트", "이미지", "둘 다"):
    sc = S[name].float().masked_fill(excl | ~tail, float("-inf"))
    for N in (20, 50, 100):
        top = sc.topk(N, dim=1).indices
        hit = gtm.gather(1, top)
        n_new = hit.sum().item()
        newgt[(name, N)] = n_new
        print(f"  {name:6s} {N:4d} {n_new:7,d} {n_new / (gt_tail - gt_tail_cov):12.1%} {n_new / (nU * N):9.4%} "
              f"{n_new / (nU * N) / prec_old:8.2f}x {n_new / den.sum():+10.4f}")
    del sc

# ── (2) 순위 구분력 (기존 비인기 후보) ──
t_ = torch.as_tensor
feat = {name: S[name][t_(cr, device=dev), t_(ci, device=dev)].float().cpu().numpy() for name in ("텍스트", "이미지")}
lg = np.log(np.clip(pred, 1e-7, 1 - 1e-7) / (1 - np.clip(pred, 1e-7, 1 - 1e-7)))
m = cand_tail
pos = np.flatnonzero(m & is_gt)
neg = np.random.default_rng(0).choice(np.flatnonzero(m & ~is_gt), min(400_000, (m & ~is_gt).sum()), replace=False)
sel = np.r_[pos, neg]
y = is_gt[sel]
print(f"\n== (2) 기존 비인기 후보에서 정답 구분력 (정답 {len(pos):,}개 vs 오답 표본 {len(neg):,}개, 로지스틱 회귀 5-fold AUC)")
for nm, cols in (("V6 점수만", [lg]), ("+ 텍스트", [lg, feat["텍스트"]]), ("+ 이미지", [lg, feat["이미지"]]),
                 ("+ 둘 다", [lg, feat["텍스트"], feat["이미지"]])):
    X = np.column_stack([c[sel] for c in cols])
    X = (X - X.mean(0)) / X.std(0)
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
    print(f"  {nm:10s} AUC {roc_auc_score(y, p):.4f}")
for name in ("텍스트", "이미지"):
    print(f"  ({name} 유사도 하나만 AUC {roc_auc_score(y, feat[name][sel]):.4f})")

# ── (3) 다시 정렬 ──
def hits(score):
    o = np.lexsort((-score, cr))
    r = cr[o]
    first = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(r)]))
    top = o[(np.arange(len(r)) - start) < K]
    return np.bincount(cr[top], weights=is_gt[top].astype(float), minlength=nU)


def paired(name, h, h0):
    d = h - h0
    idx = np.random.default_rng(0).integers(0, nU, (2000, nU))
    b = d[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    print(f"  >> {name}: {d.sum() / den.sum():+.5f} ({d.sum() / h0.sum() * 100:+.2f}%)  95% CI [{lo:+.5f}, {hi:+.5f}]  P(≤0)={(b <= 0).mean():.3f}")


h0 = hits(lg)
print(f"\n== (3) V6 점수(로짓) + β·유사도(표준화)로 다시 정렬. 기준 V6 혼합 Recall@20 = {h0.sum() / den.sum():.5f}")
zf = {n: (feat[n] - z[n][0]) / z[n][1] for n in ("텍스트", "이미지")}
zf["둘 다"] = zf["텍스트"] + zf["이미지"]
half = np.random.default_rng(7).random(nU) < 0.5
grid = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
for name, f, only_tail in (("텍스트", zf["텍스트"], False), ("이미지", zf["이미지"], False),
                           ("이미지(비인기만)", zf["이미지"], True), ("둘 다", zf["둘 다"], False)):
    add = np.where(cand_tail, f, 0) if only_tail else f
    H = {b: hits(lg + b * add) for b in grid}
    pick = {k: max(grid, key=lambda b: H[b][mm].sum() / den[mm].sum()) for k, mm in (("앞", half), ("뒤", ~half))}
    h_cv = np.where(half, H[pick["뒤"]], H[pick["앞"]])
    print(f"  [{name}] " + " ".join(f"{b:g}:{H[b].sum() / den.sum():.5f}" for b in grid)
          + f"  | 교차 선택 β 앞 {pick['앞']:g} / 뒤 {pick['뒤']:g} → {h_cv.sum() / den.sum():.5f}")
    paired(f"{name} 교차 선택 − V6", h_cv, h0)
log("끝")
