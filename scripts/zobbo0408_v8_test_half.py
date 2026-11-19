"""Build one full-history V8 test-user half without materializing all users."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V3 = Path(__file__).resolve().parent / "V3_MultVAE_QmapSubsampleMix"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3 / "gnoesj_base"))
sys.path.insert(0, str(V3))

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402

import features as V8F  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=("A", "B"))
    args = parser.parse_args()
    output = OUTPUT_DIR / f"kwonyeonghun_F9_test_{args.part}.pkl"
    if output.exists():
        print(f"[test-half] cached={output}")
        return

    users = np.sort(load_test_users())
    users_a = np.random.default_rng(0).choice(
        users, len(users) // 2, replace=False
    )
    selected = users_a if args.part == "A" else np.setdiff1d(users, users_a)
    start = time.time()
    builder = V8F.FeatureBuilderV3(load_train(), V8F.load_M())
    frame = builder.build(np.sort(selected))
    pd.to_pickle(frame, output)
    print(
        f"[test-half] saved={output} rows={len(frame):,} "
        f"users={len(selected):,} time={time.time() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
