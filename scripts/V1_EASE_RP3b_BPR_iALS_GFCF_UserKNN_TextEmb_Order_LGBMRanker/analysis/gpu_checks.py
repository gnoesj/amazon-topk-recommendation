import sys, time
import numpy as np
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from src.config import OUTPUT_DIR
from src.data import load_train, to_csr
from src.metrics import gt_from_df, recall_at_k
from src.split import split_per_user
from src.topk import topk_batched
import ease, gpu
print("장치:", gpu.device_name())
tr, va = split_per_user(load_train()); X = to_csr(tr); gt = gt_from_df(va); users = np.fromiter(gt.keys(), dtype=np.int32)
ev = lambda fn: recall_at_k(topk_batched(fn, users, X), gt)
t = time.time(); B = ease.fit_ease(X, 300.0); t1 = time.time(); r = ev(lambda us: X[us] @ B)
print(f"EASE  GPU  fit {t1 - t:5.1f}s  전체 {time.time() - t:5.1f}s  Recall@20 {r:.5f}  (CPU: fit 12s, 0.04781)"); del B
t = time.time(); P, Q, b = gpu.fit_bpr(X, dim=128, epochs=30, lr=5e-3, reg=1e-2)
print(f"BPR   GPU  fit {time.time() - t:5.1f}s  Recall@20 {ev(lambda us: P[us] @ Q.T + b):.5f}  (CPU: 52s, 최재성 기록 0.03743)")
t = time.time(); P, Q = gpu.fit_ials(X, dim=64, alpha=20.0, reg=10.0, iters=12)
print(f"iALS  GPU  fit {time.time() - t:5.1f}s  Recall@20 {ev(lambda us: P[us] @ Q.T):.5f}  (CPU: 78s, 최재성 기록 0.03535)")
E0 = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy")
texts = gpu.item_texts(); t = time.time(); E1 = gpu.encode_texts(texts)
cos = (E0 * E1).sum(1)
print(f"임베딩 GPU  {len(texts):,}개 {time.time() - t:5.1f}s  CPU 캐시와 cosine 최소 {cos.min():.6f} 평균 {cos.mean():.6f}  (CPU: 약 8분)")
