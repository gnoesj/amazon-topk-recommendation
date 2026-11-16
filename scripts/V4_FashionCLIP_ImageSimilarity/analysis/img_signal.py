"""이미지 신호 검증: 정답 상품이 '유저가 이전에 산 옷'과 더 비슷하게 생겼는가, 그 정보가 텍스트로 설명되지 않는가.

비교 쌍 (fold 42의 숨긴 정답 기준, 같은 유저)
  정답          : (유저, 정답 아이템)
  인기 무작위    : 같은 유저에게 인기도 비례로 뽑은 아이템 (이미 본 것 제외)
  같은 카테고리  : 정답과 같은 세부 카테고리에서 인기도 비례로 뽑은 다른 아이템 → '어떤 종류의 옷인가'를 통제
측정
  (a) 정답 vs 인기 무작위 AUC      (b) 정답 vs 같은 카테고리 AUC  ← 디자인 자체의 신호
  (c) 텍스트 feature만 vs 텍스트+이미지 로지스틱 회귀 AUC (같은 카테고리 쌍)  ← 텍스트로 설명 안 되는 몫
  (d) 이미지 유사도 top-N이 V3 후보 밖 정답을 얼마나 새로 잡는가
"""
import sys
import time

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import images  # noqa: E402
from gnoesj_features import load_meta_arrays  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

from src.config import K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.split import split_per_user  # noqa: E402

t0 = time.time()
train = load_train()
tr, va = split_per_user(train, seed=SEED)
X = to_csr(tr)
M = load_meta_arrays()
leaf, cat2 = M["leaf"], M["cat2"]
E = {"FashionCLIP": images.embed("fclip"), "CLIP": images.embed("clip"),
     "텍스트(bge)": np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy"), "텍스트(LSA)": M["lsa"]}
has_img = np.abs(E["FashionCLIP"]).sum(1) > 0
print(f"이미지 있는 아이템 {has_img.sum():,}/{N_ITEMS:,}")

# ── 비교 쌍 ──
rng = np.random.default_rng(0)
pop = np.asarray(X.sum(0)).ravel().astype(float)
u = va.user_id.to_numpy()
it = va.item_id.to_numpy()
seen = lambda uu, ii: np.asarray(X[uu, ii]).ravel() > 0  # noqa: E731
r_pop = rng.choice(N_ITEMS, len(u), p=pop / pop.sum())
for _ in range(5):
    bad = seen(u, r_pop) | (r_pop == it)
    r_pop[bad] = rng.choice(N_ITEMS, bad.sum(), p=pop / pop.sum())
groups = pd.Series(np.arange(N_ITEMS)).groupby(leaf).apply(np.array).to_dict()
r_cat = np.empty_like(it)
for k, (uu, ii) in enumerate(zip(u, it)):
    g = groups[leaf[ii]]
    g = g[g != ii]
    if len(g) == 0:
        r_cat[k] = -1
        continue
    p = pop[g] / pop[g].sum()
    for _ in range(5):
        c = rng.choice(g, p=p)
        if X[uu, c] == 0:
            break
    r_cat[k] = c
ok = (r_cat >= 0) & has_img[it] & has_img[r_pop] & np.where(r_cat >= 0, has_img[np.maximum(r_cat, 0)], False)
u, it, r_pop, r_cat = u[ok], it[ok], r_pop[ok], r_cat[ok]
print(f"비교 쌍 {len(u):,}개 (같은 카테고리 대조군이 있고 이미지가 모두 있는 정답)  ({time.time() - t0:.0f}s)")

# ── 유사도 feature: 이력과의 최대 cosine(mx), 평균 프로필 cosine(s), 같은 cat2 이력과의 최대 cosine(mxc) ──
indptr, indices = X.indptr, X.indices


def sims(Em, items):
    mx, pr, mxc = np.empty(len(u), np.float32), np.empty(len(u), np.float32), np.full(len(u), np.nan, np.float32)
    for k in range(len(u)):
        h = indices[indptr[u[k]]:indptr[u[k] + 1]]
        s = Em[h] @ Em[items[k]]
        mx[k] = s.max()
        prof = Em[h].mean(0)
        pr[k] = prof @ Em[items[k]] / (np.linalg.norm(prof) + 1e-9)
        same = cat2[h] == cat2[items[k]]
        if same.any():
            mxc[k] = s[same].max()
    return mx, pr, mxc


S = {}
for name, Em in E.items():
    t = time.time()
    S[name] = {lab: sims(Em, items) for lab, items in (("정답", it), ("인기", r_pop), ("카테고리", r_cat))}
    print(f"  {name} 유사도 계산 ({time.time() - t:.0f}s)")


def auc(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    y = np.r_[np.ones(m.sum()), np.zeros(m.sum())]
    return roc_auc_score(y, np.r_[a[m], b[m]])


print("\n== (a)(b) 정답을 대조군과 구분하는 AUC (0.5 = 구분 못 함)")
print(f"  {'임베딩':12s} {'최대유사도 vs 인기':>16s} {'프로필 vs 인기':>14s} {'최대유사도 vs 같은카테고리':>22s} {'같은cat2 최대 vs 같은카테고리':>24s}")
for name in E:
    d = S[name]
    print(f"  {name:12s} {auc(d['정답'][0], d['인기'][0]):16.3f} {auc(d['정답'][1], d['인기'][1]):14.3f} "
          f"{auc(d['정답'][0], d['카테고리'][0]):22.3f} {auc(d['정답'][2], d['카테고리'][2]):24.3f}")

print("\n== (c) 같은 카테고리 쌍에서, 텍스트 feature에 이미지 feature를 더하면 구분력이 오르는가 (로지스틱 회귀, 5-fold)")
y = np.r_[np.ones(len(u)), np.zeros(len(u))]


def feat(names):
    cols = []
    for n in names:
        for j in range(3):
            v = np.r_[S[n]["정답"][j], S[n]["카테고리"][j]]
            cols += [np.nan_to_num(v, nan=-1.0), np.isnan(v).astype(float)] if j == 2 else [v]
    return np.column_stack(cols)


base = ["텍스트(bge)", "텍스트(LSA)"]
for label, names in (("텍스트만", base), ("텍스트 + CLIP", base + ["CLIP"]), ("텍스트 + FashionCLIP", base + ["FashionCLIP"]),
                     ("텍스트 + 둘 다", base + ["CLIP", "FashionCLIP"])):
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), feat(names), y, cv=5, method="predict_proba")[:, 1]
    print(f"  {label:20s} AUC {roc_auc_score(y, p):.4f}")

print("\n== (d) 이미지 유사도 top-N이 V3 후보 밖 정답을 얼마나 새로 잡는가 (fold 42, 전체 검증 유저)")
import torch  # noqa: E402

F = pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_F9_o42.pkl", )[["user_id", "item_id"]]
cand = set((F["user_id"].to_numpy().astype(np.int64) * 100000 + F["item_id"].to_numpy()).tolist())
del F
gt = va.groupby("user_id").item_id.apply(set).to_dict()
denom = sum(min(len(g), K) for g in gt.values())
users = np.array(sorted(gt))
dev = "cuda" if torch.cuda.is_available() else "cpu"
for name in ("FashionCLIP", "CLIP"):
    Et = torch.from_numpy(E[name]).to(dev)
    for how in ("최대유사도", "프로필"):
        top = {}
        for uu in users:
            h = torch.from_numpy(indices[indptr[uu]:indptr[uu + 1]].astype(np.int64)).to(dev)
            sc = (Et[h] @ Et.T).max(0).values if how == "최대유사도" else Et[h].mean(0) @ Et.T
            sc[h] = -9
            top[uu] = torch.topk(sc, 100).indices.cpu().numpy()
        for n in (50, 100):
            nc = nh = 0
            for uu in users:
                for i in top[uu][:n]:
                    if uu * 100000 + int(i) not in cand:
                        nc += 1
                        nh += int(i) in gt[uu]
            print(f"  {name:11s} {how:5s} top{n:<3d}: 새 후보/유저 {nc / len(users):5.1f}, 상한 +{nh / denom:.4f}, 새 후보 정답 비율 {nh / max(nc, 1) * 100:.3f}%")
print(f"(전체 {time.time() - t0:.0f}s)")
