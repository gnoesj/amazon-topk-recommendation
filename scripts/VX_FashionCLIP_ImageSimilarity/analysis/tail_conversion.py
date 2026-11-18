"""기존 후보 중 '텍스트 출처(lsa·st)로만 뽑힌 후보'가 실제로 top-20에 드는 비율 — 내용 기반 새 후보의 현실적인 전환율.
대상: fold 42 B 유저 (V6 로컬 검증과 같은 유저·후보·예측, outputs/V6_local/ 필요)

    python scripts/VX_FashionCLIP_ImageSimilarity/analysis/tail_conversion.py
"""
import sys

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from features import BIT  # noqa: E402  (lsa·st 비트는 V3~V6·VX 모두 같음)

from src.config import K, N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

F = pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_F9_o42_B.pkl")[["user_id", "item_id", "src", "y"]]  # V3~V6 fold 42 B 유저
D = OUTPUT_DIR / "V6_local"
cu, ci = np.load(D / "ob_ui.npy")
assert np.array_equal(F["user_id"].to_numpy(), cu) and np.array_equal(F["item_id"].to_numpy(), ci)
pred = 0.7 * (np.load(D / "pred_xgb_s42.npy") + np.load(D / "pred_xgb_s43.npy")) / 2     + 0.3 * (np.load(D / "pred_cat_s42.npy") + np.load(D / "pred_cat_s43.npy")) / 2
tr, _ = split_per_user(load_train(), seed=SEED)
pop = np.bincount(tr["item_id"].to_numpy(), minlength=N_ITEMS)
o = np.lexsort((-pred, cu))
r = cu[o]
first = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
start = np.repeat(first, np.diff(np.r_[first, len(r)]))
intop = np.zeros(len(cu), bool)
intop[o[(np.arange(len(r)) - start) < K]] = True
src = F["src"].to_numpy().astype(np.int64)
y = F["y"].to_numpy() == 1
text = BIT["lsa_50"] | BIT["lsa_100"] | BIT["st_50"] | BIT["st_100"]
only_text = ((src & text) != 0) & ((src & ~text) == 0)
tail = pop[ci] < 50
nU = len(np.unique(cu))
print(f"{'후보 종류':24s} {'후보/유저':>8s} {'정답 수':>7s} {'정밀도':>8s} {'정답→top20':>10s} {'적중 수':>6s}")
for nm, m in (("전체", np.ones(len(cu), bool)), ("비인기 전체", tail), ("텍스트로만 뽑힘", only_text),
              ("텍스트로만 뽑힘, 비인기", only_text & tail), ("비인기, 협업 출처 포함", tail & ~only_text)):
    g = y & m
    print(f"{nm:24s} {m.sum() / nU:8.1f} {g.sum():7,d} {g.sum() / max(m.sum(), 1):8.4%} {(g & intop).sum() / max(g.sum(), 1):10.1%} {(g & intop).sum():6,d}")
