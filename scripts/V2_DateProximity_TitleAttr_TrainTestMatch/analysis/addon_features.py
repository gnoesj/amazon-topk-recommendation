"""안 쓰던 데이터로 만든 추가 feature를 기존 fold(F6)에 맞춰 계산해 저장.
usage: python -I addon_features.py <root> <V1 folder name> <seed ...>"""
import json
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[3] / "scripts" / "V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker"
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from ease import fit_ease  # noqa: E402
from features import fold_path  # noqa: E402
from gnoesj_rp3b import RP3b  # noqa: E402

from src.config import DATA_DIR, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.split import split_per_user  # noqa: E402

DAY = 86_400_000
TAGS = {
    "plus": r"plus size|\bplus\b|\b[1-5]x\b|\bxxl\b|\bxxxl\b", "maternity": r"maternity|nursing|pregnan", "petite": r"\bpetite\b",
    "bigtall": r"big (&|and) tall|\btall\b", "wide": r"\bwide\b", "toddler": r"toddler|baby|infant|newborn", "girls": r"\bgirls?\b",
    "boys": r"\bboys?\b", "men": r"(?<!wo)\bmen'?s?\b", "kids": r"\bkids?\b|youth|junior", "scrubs": r"scrub|medical|nurse",
    "costume": r"costume|cosplay|halloween", "athletic": r"yoga|workout|athletic|running|gym|sport", "swim": r"swim|bikini|beach|tankini",
    "winter": r"winter|thermal|fleece|snow|warm", "formal": r"wedding|bridal|prom|formal|cocktail",
    "work": r"steel toe|safety|work boot|\bwork\b", "western": r"western|cowboy|cowgirl", "compression": r"compression",
    "jewelry": r"earring|necklace|bracelet|\bring\b|pendant", "watch": r"\bwatch", "bag": r"wallet|handbag|purse|backpack|tote",
    "socks": r"\bsocks?\b", "hat": r"\bhat\b|\bcap\b|beanie", "sunglasses": r"sunglass", "bra": r"\bbra\b|lingerie|panty|panties",
    "sleepwear": r"pajama|sleepwear|nightgown|robe", "vintage": r"vintage|retro|1950s", "boho": r"boho|bohemian",
    "sexy": r"sexy|club|bodycon", "graphic": r"funny|novelty|graphic|christmas",
}
MAT = {"cotton": r"cotton", "polyester": r"polyester", "leather": r"leather", "wool": r"\bwool|cashmere", "silk": r"silk|satin",
       "linen": r"linen", "denim": r"denim|jean", "spandex": r"spandex|elastane", "nylon": r"nylon", "rayon": r"rayon|viscose",
       "metal": r"sterling|stainless|gold|silver", "rubber": r"rubber sole", "synthetic": r"synthetic sole"}
RATE_W = {1: 0.70, 2: 0.77, 3: 0.84, 4: 1.00, 5: 0.90}  # 평점별 '함께 구매' lift(1.37~1.94)에 비례
NEW_COLS = ["a_tag", "a_mat", "d_w1", "d_w7", "d_w30", "s_rp3_rate", "s_ease_rate", "q_rp3_rate", "n_src"]

rows = [json.loads(l) for l in open(DATA_DIR / "item_meta.jsonl", encoding="utf-8")]
rows.sort(key=lambda r: r["item_id"])
title = pd.Series([(r.get("title") or "").lower() for r in rows])
feat = pd.Series([" ".join(r.get("features") or []).lower() for r in rows])


def tag_matrix(tags, text):
    T = sp.csr_matrix(np.stack([text.str.contains(p, regex=True).to_numpy() for p in tags.values()], 1).astype(np.float32))
    w = np.log(N_ITEMS / (np.asarray(T.sum(0)).ravel() + 1)).astype(np.float32)  # 드문 속성일수록 큰 가중
    return T, np.asarray(T.multiply(w).todense(), dtype=np.float32)  # (items x tags) dense


T_tag, Tw_tag = tag_matrix(TAGS, title)
T_mat, Tw_mat = tag_matrix(MAT, feat)
train = load_train()
d0 = train.timestamp.min() // DAY
n_days = int(train.timestamp.max() // DAY - d0 + 1)


def build(seed):
    t0 = time.time()
    tr = train if seed is None else split_per_user(train, seed=seed)[0]
    F = pd.read_pickle(fold_path(seed))[["user_id", "item_id", "src", "s_rp3"]]
    X = to_csr(tr)
    n_u = np.maximum(np.asarray(X.sum(1)).ravel(), 1)
    pop = np.maximum(np.asarray(X.sum(0)).ravel(), 1).astype(np.float32)
    U_tag = np.asarray((sp.diags(1 / n_u) @ X @ T_tag).todense(), dtype=np.float32)  # 유저 이력 중 그 속성 비율
    U_mat = np.asarray((sp.diags(1 / n_u) @ X @ T_mat).todense(), dtype=np.float32)
    ud = (tr.timestamp // DAY - d0).to_numpy()
    A = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.user_id, ud)), shape=(N_USERS, n_days))
    Dt = sp.csr_matrix((np.ones(len(tr), np.float32), (tr.item_id, ud)), shape=(N_ITEMS, n_days)).T.tocsr()
    acc, Aw = A.copy(), {}
    for s in range(1, 31):
        acc = acc + sp.hstack([A[:, s:], sp.csr_matrix((N_USERS, s))]) + sp.hstack([sp.csr_matrix((N_USERS, s)), A[:, :-s]])
        if s in (1, 7, 30):
            m = acc.tocsr().copy()
            m.data[:] = 1
            Aw[s] = m
    Xr = sp.csr_matrix((tr.rating.map(RATE_W).to_numpy().astype(np.float32), (tr.user_id, tr.item_id)), shape=(N_USERS, N_ITEMS))
    W = RP3b(X).weights(0.4, 0.3)
    B = fit_ease(X, 200.0)
    print(f"  seed={seed}: 준비 {time.time() - t0:.0f}s, 행 {len(F):,}")
    u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
    out = {k: np.empty(len(F), np.float32) for k in NEW_COLS}
    users = np.unique(u)
    for s in range(0, len(users), 1024):
        ub = users[s:s + 1024]
        a, z = np.searchsorted(u, ub[0]), np.searchsorted(u, ub[-1], "right")
        r, c = np.searchsorted(ub, u[a:z]), i[a:z]
        out["a_tag"][a:z] = (U_tag[ub] @ Tw_tag.T)[r, c]
        out["a_mat"][a:z] = (U_mat[ub] @ Tw_mat.T)[r, c]
        for w in (1, 7, 30):
            out[f"d_w{w}"][a:z] = (Aw[w][ub] @ Dt).toarray()[r, c] / pop[c]
        out["s_rp3_rate"][a:z] = (Xr[ub] @ W).toarray()[r, c]
        out["s_ease_rate"][a:z] = np.asarray(Xr[ub] @ B)[r, c]
    out["q_rp3_rate"] = out["s_rp3_rate"] / (F["s_rp3"].to_numpy() + 1e-9)
    src = F["src"].to_numpy().astype(np.uint16)
    out["n_src"] = sum(((src >> b) & 1) for b in range(15)).astype(np.float32)
    path = OUTPUT_DIR / ("kwonyeonghun_A2_test.pkl" if seed is None else f"kwonyeonghun_A2_s{seed}.pkl")
    pd.to_pickle(pd.DataFrame(out), path)
    print(f"  seed={seed}: 저장 {path.name} ({time.time() - t0:.0f}s)")


for s in sys.argv[1:]:
    build(None if s == "test" else int(s))
