"""[V10] fold마다 FREEDOM을 그 fold의 보이는 이력으로 학습해 랭커 특징(fr_s, fr_rank)을 붙인다 — 담당: kwonyeonghun (권영훈)

  학습 fold 32개 (V9과 같은 분할 시드)  : A·B 유저 표본 파일 → 특징을 붙인 사본 …sub20f.pkl (V9 표본 파일은 그대로 둠)
  fold 42 B 유저 전체 후보 (로컬 평가)  : 행 순서대로 특징 배열 o42_B.npy (원본에 붙이지 않아 디스크 절약)
  P용 서브샘플 fold 16~23 (A·B 전체)    : o{s}_{A|B}.npy
  test (A·B 전체, FREEDOM = 전체 train) : test_{A|B}.npy
  임베딩: V10_freedom/emb_{fold}.npz (float16)
이미 만든 것은 건너뜀. fold마다 여유 디스크·GPU 최대 메모리·RAM 여유를 기록.

    python scripts/V10_FreedomGraphFeature/freedom_feats.py
"""
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
import gpu  # noqa: E402
from features import fold_path  # noqa: E402
from freedom import FreedomModel, item_graph  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

D = OUTPUT_DIR / "V10_freedom"
EPOCHS = 60
P_SUBS = list(range(16, 24))
NEW = ["fr_s", "fr_rank"]


def f_path(sub):
    return sub.with_name(sub.stem + "f.pkl")


def free_ram_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong)] + [(f"x{k}", ctypes.c_ulonglong) for k in range(5)]
        m = MS()
        m.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.avail / 1e9
    except Exception:
        return float("nan")


def main():
    D.mkdir(exist_ok=True)
    train = load_train()
    tu = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(tu), len(tu) // 2, replace=False)  # V8·V9과 같은 A 유저
    E_st = gpu.load_st_embeddings()
    IG = item_graph(load_meta_arrays(), E_st)
    jobs = [("train", o) for o in MF.TRAIN_FOLDS] + [("p", s) for s in P_SUBS] + [("test", None)]
    for kind, o in jobs:
        name = "test" if kind == "test" else f"o{o}"
        t = time.time()
        if kind == "train":
            subs = MF.subs_of(o, A)
            outs = [f_path(q) for q in subs] + ([D / "o42_B.npy"] if o == 42 else [])
        else:
            halves = [fold_path(None if kind == "test" else o).with_name(
                fold_path(None if kind == "test" else o).stem + f"_{h}.pkl") for h in "AB"]
            outs = [D / f"{name}_{h}.npy" for h in "AB"]
        if all(q.exists() for q in outs):
            log(f"{name}: 이미 있음")
            continue
        torch.cuda.reset_peak_memory_stats()
        df = train if kind == "test" else split_per_user(train, seed=o)[0]
        fm = FreedomModel(df, E_st, IG)
        fm.train_epochs(EPOCHS)
        fm.save(D / f"emb_{name}.npz")
        if kind == "train":
            for q in subs:
                if not f_path(q).exists():
                    F = pd.read_pickle(q)
                    F["fr_s"], F["fr_rank"] = fm.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())
                    pd.to_pickle(F, f_path(q))
                    del F
            if o == 42 and not (D / "o42_B.npy").exists():
                F = pd.read_pickle(R.halves(42, None, A)[1])
                np.save(D / "o42_B.npy", np.stack(fm.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())))
                del F
        else:
            for h, out in zip(halves, outs):
                if not out.exists():
                    F = pd.read_pickle(h)
                    np.save(out, np.stack(fm.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())))
                    del F
        del fm
        torch.cuda.empty_cache()
        log(f"{name}: FREEDOM {EPOCHS} 에폭 + 특징 ({time.time() - t:.0f}s) | 여유 디스크 {shutil.disk_usage(D).free / 1e9:.0f}GB, "
            f"GPU 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB, RAM 여유 {free_ram_gb():.1f}GB")


if __name__ == "__main__":
    main()
