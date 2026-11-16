"""순서 신호 검증: 양옆 이웃이 모두 가진 아이템을 내가 안 갖고 있으면, 그게 숨겨진 정답일 확률은?
숨기는 비율 h를 바꿔가며 측정 → 이론(진입 아이템 가설)이 맞으면 정밀도 ≈ a·0.8h/(0.8h+0.2)."""
import sys
import numpy as np, pandas as pd, scipy.sparse as sp
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR, N_USERS, N_ITEMS
from src.data import load_train, to_csr
from src.split import split_per_user

rv = pd.read_json(DATA_DIR / "train_reviews.jsonl", lines=True)[["user_id"]]
first = rv.reset_index().groupby("user_id")["index"].min().sort_values()
order = first.index.to_numpy()                      # 블록 순서 → user_id
train = load_train()

def shift(M, d):                                     # 블록 순서에서 d칸 떨어진 유저의 행
    Mo = M[order]
    n = Mo.shape[0]
    if d > 0:  out = sp.vstack([sp.csr_matrix((d, N_ITEMS), dtype=M.dtype), Mo[:n - d]])
    else:      out = sp.vstack([Mo[-d:], sp.csr_matrix((-d, N_ITEMS), dtype=M.dtype)])
    return out.tocsr()

def measure(h, seed=42):
    tr, va = split_per_user(train, val_ratio=h, seed=seed)
    X, V = to_csr(tr), to_csr(va)
    Xo, Vo = X[order], V[order]
    prev, nxt = shift(X, 1), shift(X, -1)
    out = {}
    cands = {
        "양옆 모두 보유(샌드위치)": prev.multiply(nxt),
        "양옆 중 하나 이상": ((prev + nxt) > 0).astype(np.float32),
    }
    w2 = sum(shift(X, d) for d in (-2, -1, 1, 2))
    cands["±2 중 2명 이상"] = (w2 >= 2).astype(np.float32)
    cands["±2 중 3명 이상"] = (w2 >= 3).astype(np.float32)
    for name, C in cands.items():
        C = C.tocsr(); C = C - C.multiply(Xo); C.eliminate_zeros()    # 내가 이미 가진 건 제외
        hit = C.multiply(Vo).nnz
        out[name] = (C.nnz, hit, hit / max(C.nnz, 1), hit / V.nnz)
    return out, V.nnz

for h in (0.1, 0.2, 0.4):
    res, ngt = measure(h)
    theory = 0.8 * h / (0.8 * h + 0.2)
    print(f"\n== 숨긴 비율 {h:.0%} (정답 {ngt:,}개) | 가설이 완벽할 때 기대 정밀도 {theory:.3f}")
    for name, (n, hit, prec, rec) in res.items():
        print(f"  {name:22s} 예측 {n:>7,}개  적중 {hit:>6,}  정밀도 {prec:.3f}  (기대 대비 {prec/theory:.2f})  recall 기여 {rec:.4f}")
