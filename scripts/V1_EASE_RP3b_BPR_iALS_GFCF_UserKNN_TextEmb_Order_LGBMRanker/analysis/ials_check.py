import sys, time
import numpy as np
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from src.data import load_train, to_csr
from src.metrics import gt_from_df, recall_at_k
from src.split import split_per_user
from src.topk import topk_batched
import gnoesj_mf, gpu
tr, va = split_per_user(load_train()); X = to_csr(tr); gt = gt_from_df(va); users = np.fromiter(gt.keys(), dtype=np.int32)
ev = lambda P, Q: recall_at_k(topk_batched(lambda us: P[us] @ Q.T, users, X), gt)
for iters in (1, 12):
    t = time.time(); Pc, Qc = gnoesj_mf.fit_ials(X, dim=64, alpha=20.0, reg=10.0, iters=iters); tc = time.time() - t
    t = time.time(); Pg, Qg = gpu.fit_ials(X, dim=64, alpha=20.0, reg=10.0, iters=iters); tg = time.time() - t
    S_c, S_g = Pc[:500] @ Qc.T, Pg[:500] @ Qg.T
    print(f"iters={iters:2d}  CPU {tc:5.1f}s Recall {ev(Pc, Qc):.5f} | GPU {tg:5.1f}s Recall {ev(Pg, Qg):.5f} | "
          f"점수 최대 차이 {np.abs(S_c - S_g).max():.2e} (점수 크기 {np.abs(S_c).max():.2f})")
