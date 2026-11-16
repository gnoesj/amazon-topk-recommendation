"""Mult-VAE 단독 성능과 에폭 수 확인 (fold 42, A 유저 정답으로만 — B 유저는 최종 비교 전용).
그리고 V2 후보 밖 정답을 VAE top-N이 얼마나 새로 잡는지(후보 상한 증가량) 측정."""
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
import gpu  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.topk import topk_batched  # noqa: E402

train = load_train()
tr, va = split_per_user(train, seed=SEED)
X = to_csr(tr)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
gtA = {u: gt[u] for u in A}
evalA = lambda fn: recall_at_k(topk_batched(fn, A, X), gtA)  # noqa: E731
print("장치:", gpu.device_name())
t = time.time()
model = gpu.fit_multvae(X, epochs=int(sys.argv[1]) if len(sys.argv) > 1 else 200, eval_fn=evalA, eval_every=25)
print(f"학습 {time.time() - t:.0f}s")

# 후보 상한 증가량: V2 후보(F8 o42) 밖 정답 중 VAE top-N이 새로 잡는 것 (전체 val 유저)
F = pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_F8_o42.pkl")[["user_id", "item_id"]]
cand = set((F["user_id"].to_numpy().astype(np.int64) * 100000 + F["item_id"].to_numpy()).tolist())
del F
denom = sum(min(len(g), K) for g in gt.values())
for n in (50, 100, 150):
    rec = topk_batched(lambda us: gpu.vae_scores(model, X[us]), users, X, k=n)
    new_hit = new_cand = 0
    for u, items in rec.items():
        for i in items:
            if u * 100000 + i not in cand:
                new_cand += 1
                new_hit += i in gt[u]
    print(f"  VAE top{n}: 새 후보/유저 {new_cand / len(users):.1f}, 상한 +{new_hit / denom:.4f}, 새 후보 정답 비율 {new_hit / max(new_cand, 1) * 100:.3f}%")
