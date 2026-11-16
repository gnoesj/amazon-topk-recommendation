"""안 쓰는 데이터 조사 2: 신호별 lift (숨긴 정답 쌍 vs 같은 유저의 인기도 비례 무작위 아이템)."""
import json
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR, N_ITEMS, N_USERS  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.split import split_per_user  # noqa: E402

DAY = 86_400_000
rows = [json.loads(l) for l in open(DATA_DIR / "item_meta.jsonl", encoding="utf-8")]
rows.sort(key=lambda r: r["item_id"])
train = load_train()
tr, va = split_per_user(train)
X = to_csr(tr)
pop = np.asarray(X.sum(0)).ravel()
rng = np.random.default_rng(0)
u = va.user_id.to_numpy()
it = va.item_id.to_numpy()
ir = rng.choice(N_ITEMS, len(u), p=pop / pop.sum())
for _ in range(3):  # 이미 본 아이템이 뽑히면 다시 뽑기
    bad = np.asarray(X[u, ir]).ravel() > 0
    ir[bad] = rng.choice(N_ITEMS, bad.sum(), p=pop / pop.sum())


def onehot(codes):
    return sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), codes)), shape=(N_ITEMS, codes.max() + 1))


def has(U, codes, items):  # 유저 이력에 items의 속성값이 있는가
    return np.asarray(U[u, codes[items]]).ravel() > 0


def line(name, a, b, extra=""):
    print(f"  {name:44s} 정답 {a.mean() * 100:6.2f}%  무작위 {b.mean() * 100:6.2f}%  lift {a.mean() / max(b.mean(), 1e-9):5.2f} {extra}")


store = pd.factorize(pd.Series([r.get("store") or f"__na{r['item_id']}" for r in rows]))[0]
leaf = pd.factorize(pd.Series([">".join((r.get("categories") or [])[1:]) for r in rows]))[0]
U_store, U_leaf = (X @ onehot(store)).tocsr(), (X @ onehot(leaf)).tocsr()
st_t, st_r = has(U_store, store, it), has(U_store, store, ir)
lf_t, lf_r = has(U_leaf, leaf, it), has(U_leaf, leaf, ir)
print("== (기준) 이미 쓰고 있는 신호")
line("같은 브랜드가 이력에 있음", st_t, st_r)
line("같은 세부 카테고리가 이력에 있음", lf_t, lf_r)
new_t, new_r = ~st_t & ~lf_t, ~st_r & ~lf_r  # 기존 메타 신호가 침묵하는 쌍

print("\n== (A) 평점: 지금은 0/1로만 씀")
R = sp.csr_matrix((tr.rating.to_numpy().astype(np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
for name, lo, hi in (("4~5점 준", 4, 5), ("3점 준", 3, 3), ("1~2점 준", 1, 2)):
    Xr = R.copy()
    Xr.data = ((Xr.data >= lo) & (Xr.data <= hi)).astype(np.float32)
    Xr.eliminate_zeros()
    Us = (Xr @ onehot(store)).tocsr()
    line(f"{name} 브랜드와 같은 브랜드", has(Us, store, it), has(Us, store, ir))
C = (X.T @ X).tocsr()
C.setdiag(0)
C.eliminate_zeros()
C.data[:] = 1
print("  이력 아이템 1개가 정답과 '함께 구매' 관계일 확률 (그 이력 아이템에 준 평점별):")
for r in ():  # 이미 측정함 (평점 1→4로 갈수록 lift 1.37→1.94)
    Xr = R.copy()
    Xr.data = (Xr.data == r).astype(np.float32)
    Xr.eliminate_zeros()
    n = np.asarray(Xr[u].sum(1)).ravel().sum()
    lt = sum(Xr[u[s:s + 5000]].multiply(C[it[s:s + 5000]]).sum() for s in range(0, len(u), 5000))
    lr = sum(Xr[u[s:s + 5000]].multiply(C[ir[s:s + 5000]]).sum() for s in range(0, len(u), 5000))
    print(f"    평점 {r}: 정답 {lt / n * 100:5.2f}%  무작위 {lr / n * 100:5.2f}%  lift {lt / lr:4.2f}  (이력 {int(n):,}건)")

print("\n== (B) 상품명 속 세부 속성 (유저 이력에 그 속성이 있을 때, 정답/무작위 아이템도 그 속성일 확률)")
title = pd.Series([(r.get("title") or "").lower() for r in rows])
feat = pd.Series([" ".join(r.get("features") or []).lower() for r in rows])
TAGS = {
    "plus size": r"plus size|\bplus\b|\b[1-5]x\b|\bxxl\b|\bxxxl\b", "maternity/nursing": r"maternity|nursing|pregnan",
    "petite": r"\bpetite\b", "big & tall": r"big (&|and) tall|\btall\b", "wide (신발 폭)": r"\bwide\b",
    "toddler/baby": r"toddler|baby|infant|newborn", "girls": r"\bgirls?\b", "boys": r"\bboys?\b",
    "men": r"(?<!wo)\bmen'?s?\b", "kids/youth": r"\bkids?\b|youth|junior", "scrubs/medical": r"scrub|medical|nurse",
    "costume/cosplay": r"costume|cosplay|halloween", "athletic": r"yoga|workout|athletic|running|gym|sport",
    "swim": r"swim|bikini|beach|tankini", "winter": r"winter|thermal|fleece|snow|warm", "formal": r"wedding|bridal|prom|formal|cocktail",
    "work/safety": r"steel toe|safety|work boot|\bwork\b", "western": r"western|cowboy|cowgirl", "compression": r"compression",
    "jewelry": r"earring|necklace|bracelet|\bring\b|pendant", "watch": r"\bwatch", "bag/wallet": r"wallet|handbag|purse|backpack|tote",
    "socks": r"\bsocks?\b", "hat": r"\bhat\b|\bcap\b|beanie", "sunglasses": r"sunglass", "bra/lingerie": r"\bbra\b|lingerie|panty|panties",
    "sleepwear": r"pajama|sleepwear|nightgown|robe", "vintage/retro": r"vintage|retro|1950s", "boho": r"boho|bohemian",
    "sexy/club": r"sexy|club|bodycon", "graphic/novelty": r"funny|novelty|graphic|christmas",
}
MAT = {"cotton": r"cotton", "polyester": r"polyester", "leather": r"leather", "wool": r"\bwool|cashmere", "silk/satin": r"silk|satin",
       "linen": r"linen", "denim": r"denim|jean", "spandex": r"spandex|elastane", "nylon": r"nylon", "rayon/viscose": r"rayon|viscose",
       "silver/gold/steel": r"sterling|stainless|gold|silver", "rubber sole": r"rubber sole", "synthetic sole": r"synthetic sole"}


def tag_table(tags, text, label):
    T = sp.csr_matrix(np.stack([text.str.contains(p, regex=True).to_numpy() for p in tags.values()], 1).astype(np.float32))
    UT = (X @ T).tocsr()
    out = []
    for j, name in enumerate(tags):
        m = UT[:, j].toarray().ravel()[u] > 0
        Tj = T[:, j].toarray().ravel() > 0
        ti, ri = Tj[it], Tj[ir]
        a, b = ti[m].mean(), ri[m].mean()
        a2, b2 = ti[m & new_t].mean(), ri[m & new_r].mean()
        out.append((name, T[:, j].sum() / N_ITEMS * 100, m.mean() * 100, a * 100, b * 100, a / b, a2 / max(b2, 1e-9)))
    df = pd.DataFrame(out, columns=[label, "아이템%", "해당 유저%", "정답%", "무작위%", "lift", "lift(브랜드·카테고리 다를 때)"])
    print(df.sort_values("lift", ascending=False).round(2).to_string(index=False))
    # 종합: 유저 이력과 태그를 하나라도 공유하는가 (공유 태그 수의 가중합)
    w = np.log(N_ITEMS / (np.asarray(T.sum(0)).ravel() + 1))  # 드문 태그일수록 가중
    Un = sp.diags(1 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ UT
    sc = lambda items: np.asarray(Un[u].multiply(T[items].multiply(w)).sum(1)).ravel()  # noqa: E731
    return sc(it), sc(ir)


def summarize(name, t, r):
    thr = np.quantile(r, 0.9)
    print(f"  [{name}] 평균 정답 {t.mean():.4f} / 무작위 {r.mean():.4f} (비 {t.mean() / r.mean():.2f}) | "
          f"무작위 상위 10% 기준을 넘는 정답 비율 {np.mean(t > thr) * 100:.1f}% (lift {np.mean(t > thr) / 0.1:.2f}) | "
          f"브랜드·카테고리 다른 쌍만: {np.mean(t[new_t] > thr) / max(np.mean(r[new_r] > thr), 1e-9):.2f}")


t1, r1 = tag_table(TAGS, title, "상품명 속성")
summarize("상품명 속성 일치 점수", t1, r1)
print()
t2, r2 = tag_table(MAT, feat, "소재(특징 문구)")
summarize("소재 일치 점수", t2, r2)

print("\n== (C) 제조사 (details.Manufacturer, 52% 채워짐)")
man = pd.factorize(pd.Series([(r.get("details") or {}).get("Manufacturer") or f"__na{r['item_id']}" for r in rows]).str.lower().str.strip())[0]
U_man = (X @ onehot(man)).tocsr()
mt, mr = has(U_man, man, it), has(U_man, man, ir)
line("같은 제조사가 이력에 있음", mt, mr)
line("같은 제조사인데 브랜드(store)는 다름", mt & ~st_t, mr & ~st_r)

print("\n== (D) 리뷰 날짜: 유저가 리뷰를 쓴 날 근처에 그 아이템 리뷰가 몰려 있는가")
d0 = train.timestamp.min() // DAY
n_days = int(train.timestamp.max() // DAY - d0 + 1)
ud, idd = (tr.timestamp // DAY - d0).to_numpy(), tr.item_id.to_numpy()
A = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, ud)), shape=(N_USERS, n_days))
A.data[:] = 1
D = sp.csr_matrix((np.ones(len(tr), np.float32), (idd, ud)), shape=(N_ITEMS, n_days))
for w in (0, 1, 3, 7, 30):
    Aw = A.copy().tolil() if False else A
    acc = A.copy()
    for s in range(1, w + 1):
        acc = acc + sp.hstack([A[:, s:], sp.csr_matrix((N_USERS, s))]) + sp.hstack([sp.csr_matrix((N_USERS, s)), A[:, :-s]])
    acc = acc.tocsr()
    acc.data[:] = 1
    f = lambda items: np.concatenate([np.asarray(acc[u[s:s + 8000]].multiply(D[items[s:s + 8000]]).sum(1)).ravel()  # noqa: E731
                                      for s in range(0, len(u), 8000)]) / pop[items]
    t, r = f(it), f(ir)
    thr = np.quantile(r, 0.9)
    print(f"  ±{w:>2}일: 아이템 리뷰 중 유저 활동일 근처 비율 — 정답 {t.mean() * 100:5.2f}%  무작위 {r.mean() * 100:5.2f}%  (비 {t.mean() / r.mean():.2f}) | "
          f"상위 10% lift {np.mean(t > thr) / 0.1:.2f} | 브랜드·카테고리 다른 쌍만 {np.mean(t[new_t] > thr) / max(np.mean(r[new_r] > thr), 1e-9):.2f}")

print("\n== (E) 계절: 유저의 월별 활동 분포와 아이템의 월별 리뷰 분포가 닮았는가")
mon = pd.to_datetime(tr.timestamp, unit="ms").dt.month.to_numpy() - 1
Um = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, mon)), shape=(N_USERS, 12)).toarray()
Im = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.item_id, mon)), shape=(N_ITEMS, 12)).toarray()
Um /= np.linalg.norm(Um, axis=1, keepdims=True) + 1e-9
Imn = Im / (Im.sum(1, keepdims=True) + 1e-9) - (Im.sum(0) / Im.sum())  # 전체 분포 대비 초과분
Imn /= np.linalg.norm(Imn, axis=1, keepdims=True) + 1e-9
t, r = (Um[u] * Imn[it]).sum(1), (Um[u] * Imn[ir]).sum(1)
summarize("계절 일치 점수", t - r.min(), r - r.min())
