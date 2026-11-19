"""[V10 준비] FREEDOM 속성 그래프 방식 비교 (IDF cosine vs 일치 수) — fold 42, 60 에폭, A 유저 일부의 숨긴 정답으로 Recall@50 (평가 유저 미사용)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features  # noqa: E402,F401
import gpu  # noqa: E402
from freedom import FreedomModel, item_graph  # noqa: E402
from freedom_check import recall  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402

from src.config import SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

tr, va = split_per_user(load_train(), seed=SEED)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
Av = np.sort(np.random.default_rng(5).choice(A, 6000, replace=False))
E_st, M = gpu.load_st_embeddings(), load_meta_arrays()
for mode in ("idf", "count"):
    for seed in (0, 1):
        fm = FreedomModel(tr, E_st, item_graph(M, E_st, attr=mode), seed=seed)
        fm.train_epochs(60)
        r = recall(lambda ub: fm.scores(ub), Av, gt, (20, 50))
        log(f"속성 그래프 {mode}, 시드 {seed}: A 유저 Recall@20 {r[20]:.5f}, @50 {r[50]:.5f}")
