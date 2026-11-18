"""V9 후보 1단계 측정 (효과 없음, 번호 없는 실험으로 기록) — 시간 창 공동구매와 만족도 feature가 V8에 없는 새 정보를 주는가 (빠른 측정, fold를 새로 만들지 않음).

대상: V8 로컬 검증과 같은 fold 42 B 유저(18,022명)·같은 후보·V8 로컬 예측(outputs/V8_local/pred8.npz, outputs/V6_local/ob_ui.npy)
  시간 창 공동구매: 보이는 이력(tr)에서 같은 유저가 Δ일 안에 함께 산 상품 쌍을 센 행렬 (같은 날·3·7·30일),
                   코사인 정규화(÷√(인기도ᵢ·인기도ⱼ)) 후, 유저 점수 = 내 보이는 상품들과의 합
  만족도 × 종류·브랜드: 후보와 같은 세부 종류(leaf)·브랜드(store)의 보이는 구매에 유저가 준 평균·최저 평점
측정
  (1) 후보 확대: 기존 후보·이미 본 상품 밖에서 공동구매 점수 상위 N개 → 새로 잡히는 정답, 정밀도
  (2) 새 정보: V8 점수(로짓) + 새 feature로 로지스틱 회귀를 B 유저 절반에서 학습해 나머지 절반을 다시 정렬 (2-fold 교차) → Recall@20 짝 비교

    python scripts/VX_TimeWindowCoPurchase_Satisfaction/analysis/probe.py
"""
import ast
import json
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import DATA_DIR, K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

DAY = 86_400_000
WINDOWS = {"같은날": 0, "3일": 3, "7일": 7, "30일": 30}
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:5.0f}s] {m}")


# ── V8 로컬과 같은 유저·후보·예측 ──
train = load_train()
tr, va = split_per_user(train, seed=SEED)
users = np.array(sorted(va["user_id"].unique()))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
nU = len(usB)
row = np.full(users.max() + 1, -1)
row[usB] = np.arange(nU)
vaB = va[np.isin(va["user_id"].to_numpy(), usB)]
den = np.minimum(np.bincount(row[vaB["user_id"].to_numpy()], minlength=nU), K).astype(float)
cu, ci = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
cr = row[cu]
p = dict(np.load(OUTPUT_DIR / "V8_local" / "pred8.npz"))
p8 = 0.8 * (0.7 * p["xgb"] + 0.3 * p["cat"]) + 0.2 * p["mlp"]
lg = np.log(np.clip(p8, 1e-7, 1 - 1e-7) / (1 - np.clip(p8, 1e-7, 1 - 1e-7)))
gk = np.sort(row[vaB["user_id"].to_numpy()].astype(np.int64) * N_ITEMS + vaB["item_id"].to_numpy())
ck = cr.astype(np.int64) * N_ITEMS + ci
is_gt = np.isin(ck, gk)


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
    log(f"  >> {name}: {d.sum() / den.sum():+.5f} ({d.sum() / h0.sum() * 100:+.2f}%)  95% CI [{lo:+.5f}, {hi:+.5f}]  P(≤0)={(b <= 0).mean():.3f}")


h0 = hits(lg)
log(f"B 유저 {nU:,}명, 후보 {len(cu):,}행, 후보 안 정답 {is_gt.sum():,} / 전체 정답 {len(vaB):,}. V8 로컬 혼합 Recall@20 = {h0.sum() / den.sum():.5f}")

# ── 시간 창 공동구매 행렬 (보이는 이력 tr, 모든 유저) ──
t = tr.sort_values(["user_id", "timestamp"])
U, I, T = t["user_id"].to_numpy(), t["item_id"].to_numpy(), t["timestamp"].to_numpy()
bounds = np.r_[0, np.flatnonzero(U[1:] != U[:-1]) + 1, len(U)]
ra, rb, gap, sday = [], [], [], []
for a, b in zip(bounds[:-1], bounds[1:]):
    if b - a < 2:
        continue
    x, y = np.triu_indices(b - a, 1)
    dt = np.abs(T[a + x] - T[a + y])
    keep = dt <= 30 * DAY
    ra.append(I[a + x][keep]); rb.append(I[a + y][keep]); gap.append(dt[keep])
    sday.append((T[a + x][keep] // DAY) == (T[a + y][keep] // DAY))
ra, rb, gap, sday = map(np.concatenate, (ra, rb, gap, sday))
pop = np.bincount(I, minlength=N_ITEMS).astype(np.float64)
log(f"30일 안 공동구매 쌍 {len(ra):,}개 (그중 같은 날 {sday.sum():,})")


def comat(mask):
    C = sp.coo_matrix((np.ones(mask.sum(), np.float32), (ra[mask], rb[mask])), shape=(N_ITEMS, N_ITEMS)).tocsr()
    C = C + C.T
    d = 1 / np.sqrt(np.maximum(pop, 1))
    return sp.diags(d) @ C @ sp.diags(d)


inB = row[U] >= 0  # B 유저의 보이는 이력
XB = sp.csr_matrix((np.ones(inB.sum()), (row[U][inB], I[inB])), shape=(nU, N_ITEMS))
Xg = torch.tensor(XB.toarray(), dtype=torch.float16, device=dev)
cand = torch.zeros((nU, N_ITEMS), dtype=torch.bool, device=dev)
cand[torch.as_tensor(cr, device=dev), torch.as_tensor(ci, device=dev)] = True
gtm = torch.zeros((nU, N_ITEMS), dtype=torch.bool, device=dev)
gtm[torch.as_tensor(row[vaB["user_id"].to_numpy()], device=dev), torch.as_tensor(vaB["item_id"].to_numpy(), device=dev)] = True
excl = cand | (Xg > 0)
prec_old = is_gt.mean()
print(f"\n== (1) 후보 확대: 기존 후보·이미 본 상품 밖에서 공동구매 점수 상위 N개 (기존 후보 정밀도 {prec_old:.4%})")
print(f"  {'창':5s} {'N':>4s} {'새 정답':>7s} {'정밀도':>9s} {'기존 대비':>8s} {'후보 상한 +':>10s}")
co_feat = {}
for name, w in WINDOWS.items():
    mask = sday if w == 0 else (gap <= w * DAY)
    Cg = torch.tensor(comat(mask).toarray(), dtype=torch.float16, device=dev)
    S = (Xg @ Cg).float()
    co_feat[name] = S[torch.as_tensor(cr, device=dev), torch.as_tensor(ci, device=dev)].cpu().numpy()
    Sx = S.masked_fill(excl, float("-inf"))
    for N in (20, 50):
        top = Sx.topk(N, dim=1)
        ok = torch.isfinite(top.values) & (top.values > 0)
        n_new = (gtm.gather(1, top.indices) & ok).sum().item()
        n_c = ok.sum().item()
        print(f"  {name:5s} {N:4d} {n_new:7,d} {n_new / max(n_c, 1):9.4%} {n_new / max(n_c, 1) / prec_old:8.2f}x {n_new / den.sum():+10.4f}")
    del Cg, S, Sx
    torch.cuda.empty_cache()
log("공동구매 점수 계산 완료")

# ── 만족도 × 종류·브랜드 ──
leaf = np.zeros(N_ITEMS, np.int64)
store = np.zeros(N_ITEMS, np.int64)
ln, sn = {}, {}
with open(DATA_DIR / "item_meta.jsonl", encoding="utf-8") as f:
    for line in f:
        m = json.loads(line)
        k = int(m["item_id"])
        try:
            c = ast.literal_eval(m["categories"]) if isinstance(m["categories"], str) else m["categories"]
        except Exception:
            c = []
        leaf[k] = ln.setdefault(">".join(c[1:]) if c else "", len(ln))
        store[k] = sn.setdefault(str(m.get("store") or ""), len(sn))
tB = tr[np.isin(tr["user_id"].to_numpy(), usB)].assign(r=lambda d: row[d["user_id"].to_numpy()],
                                                       leaf=lambda d: leaf[d["item_id"].to_numpy()],
                                                       store=lambda d: store[d["item_id"].to_numpy()])
gl = tB.groupby(["r", "leaf"])["rating"].agg(["mean", "min", "size"])
gs = tB.groupby(["r", "store"])["rating"].agg(["mean", "size"])
C = pd.DataFrame({"r": cr, "leaf": leaf[ci], "store": store[ci]})
L = C.join(gl, on=["r", "leaf"])
S2 = C.join(gs, on=["r", "store"])
lm, lmin, lc = L["mean"].fillna(0).to_numpy(), L["min"].fillna(0).to_numpy(), L["size"].fillna(0).to_numpy()
sm, sc = S2["mean"].fillna(0).to_numpy(), S2["size"].fillna(0).to_numpy()
sat = np.column_stack([lm, lmin, (lc > 0) & (lmin <= 2), sm, (sc > 0) & (sm >= 4), lc > 0, sc > 0]).astype(np.float32)
log(f"만족도 feature: 같은 세부 종류를 산 적 있는 후보 {np.mean(lc > 0):.1%}, 그중 저평점(≤2) {np.mean((lc > 0) & (lmin <= 2)) / max(np.mean(lc > 0), 1e-9):.1%}")

# ── (2) 새 정보: 로지스틱 회귀로 다시 정렬 (B 유저 2-fold 교차) ──
print("\n== (2) V8 점수 + 새 feature로 다시 정렬 (유저 절반에서 학습 → 나머지 절반 평가)")
half = np.random.default_rng(7).random(nU) < 0.5
co = np.column_stack([np.log1p(np.maximum(co_feat[n], 0)) for n in WINDOWS]).astype(np.float32)
sets = {"공동구매(같은날)": co[:, :1], "공동구매(3·7·30일)": co[:, 1:], "공동구매(전체)": co, "만족도": sat,
        "공동구매+만족도": np.column_stack([co, sat])}
rng = np.random.default_rng(0)
for nm, F in sets.items():
    X = np.column_stack([lg, F]).astype(np.float32)
    score = np.empty(len(lg))
    aucs = []
    for k in (0, 1):
        trn = half[cr] == bool(k)
        pos = np.flatnonzero(trn & is_gt)
        neg = rng.choice(np.flatnonzero(trn & ~is_gt), 400_000, replace=False)
        idx = np.r_[pos, neg]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-9
        m = LogisticRegression(max_iter=2000).fit((X[idx] - mu) / sd, is_gt[idx])
        tst = ~trn
        score[tst] = m.decision_function((X[tst] - mu) / sd)
        aucs.append(roc_auc_score(is_gt[tst], score[tst]))
    h = hits(score)
    log(f"  [{nm}] Recall@20 {h.sum() / den.sum():.5f} (기준 {h0.sum() / den.sum():.5f}), 평가 절반 AUC {np.mean(aucs):.4f}")
    paired(f"{nm} − V8", h, h0)
base_auc = roc_auc_score(is_gt, lg)
log(f"(참고) V8 점수만의 AUC {base_auc:.4f}")
