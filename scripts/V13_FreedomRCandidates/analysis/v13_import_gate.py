"""V14 확인 실험 fold(42·1·2)를 V13 본 실행 형식으로 옮기고, FREEDOM 임베딩(V10, V12가 쓴 것)을 V13 emb 폴더에 복사.

  V14gate/folds/o{o}_{h}sub_{arm}.pkl        → V13/folds/o{o}_{h}sub_{arm}.pkl     (arm = v12, v13)
  V14gate/folds/eval/o42_Beval_{arm}_c*.pkl  → V13/folds/o42_Beval_{arm}.pkl       (묶음을 합침)
  AlphaRec 특징(s_alp, alp_rank)을 지우고 src의 AlphaRec 비트를 끔 → V13 코드가 만드는 파일과 같은 내용.
  V10_freedom/emb_{name}.npz → V13/emb/fr_{name}.npz (학습 fold 32개, P fold 8개, test)

    python v13_import_gate.py <outputs 폴더>
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
SRC, DST, EMB = OUT / "V14gate" / "folds", OUT / "V13" / "folds", OUT / "V13" / "emb"
DST.mkdir(parents=True, exist_ok=True)
EMB.mkdir(parents=True, exist_ok=True)
ALP_BIT = np.uint32(1 << 19)  # len(FT.SOURCES) + 2, V14 gate의 NEWBIT_ALP
DROP = ["s_alp", "alp_rank"]


def fix(F):
    F = F.drop(columns=DROP)
    F["src"] = (F["src"].to_numpy().astype(np.uint32) & ~ALP_BIT).astype(F["src"].dtype)
    return F


def concat_lowmem(paths):
    """묶음 파일을 미리 잡아 둔 배열에 차례로 채워 합침 (pd.concat의 2배 메모리를 피함)."""
    n = [len(pd.read_pickle(q, compression=None).index) for q in paths]
    first = fix(pd.read_pickle(paths[0]))
    cols = {c: np.empty(sum(n), first[c].dtype) for c in first.columns}
    a = 0
    for q, m in zip(paths, n):
        F = first if q == paths[0] else fix(pd.read_pickle(q))
        for c in cols:
            cols[c][a:a + m] = F[c].to_numpy()
        a += m
        del F
        first = None
    return pd.DataFrame(cols, copy=False)


for o in (42, 1, 2):
    for h in "AB":
        for arm in ("v12", "v13"):
            out = DST / f"o{o}_{h}sub_{arm}.pkl"
            if not out.exists():
                pd.to_pickle(fix(pd.read_pickle(SRC / f"o{o}_{h}sub_{arm}.pkl")), out)
                print("wrote", out.name, flush=True)
for arm in ("v12", "v13"):
    out = DST / f"o42_Beval_{arm}.pkl"
    if not out.exists():
        parts = sorted((SRC / "eval").glob(f"o42_Beval_{arm}_c*.pkl"))
        assert len(parts) == 36, len(parts)
        E = concat_lowmem(parts)
        pd.to_pickle(E, out)
        print("wrote", out.name, f"{len(E):,} rows, {E.shape[1]} cols", flush=True)
        del E
names = [f"o{o}" for o in [42, 1, 2] + list(range(3, 16)) + list(range(24, 40)) + list(range(16, 24))] + ["test"]
for name in names:
    d = EMB / f"fr_{name}.npz"
    if not d.exists():
        shutil.copyfile(OUT / "V10_freedom" / f"emb_{name}.npz", d)
print("FREEDOM copied:", len(list(EMB.glob("fr_*.npz"))), "files", flush=True)
