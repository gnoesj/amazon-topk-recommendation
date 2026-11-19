"""[V9] 새 학습 fold(분할 시드 24~39)를 만들고, 학습에 쓰는 표본 파일만 남긴다 — 담당: kwonyeonghun (권영훈)

fold 하나 = features.py --outer s (약 6분, 5.6GB) → A·B 유저 절반 → 표본 파일(정답 전부 + 오답 20%, 절반당 약 0.37GB)
→ 원본과 절반 파일은 바로 지움. 그래서 fold 16개를 더해도 남는 용량은 약 12GB (작업 중 최대 약 11GB 추가).
이미 표본 파일이 있는 fold는 건너뜀.

    python scripts/V9_MultiFold32_RankerBlend/build_folds.py
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from features import fold_path  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.data import load_test_users  # noqa: E402


def main():
    tu = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(tu), len(tu) // 2, replace=False)  # V8과 같은 A 유저
    for o in MF.NEW_FOLDS:
        t = time.time()
        base = fold_path(o)
        subs = [base.with_name(base.stem + f"_{h}sub{round(MF.NEG_RATE * 100)}.pkl") for h in "AB"]
        if all(q.exists() for q in subs):
            log(f"fold {o}: 이미 있음")
            continue
        halves = [base.with_name(base.stem + f"_{h}.pkl") for h in "AB"]
        if not base.exists() and not all(h.exists() for h in halves):
            sys.stdout.flush()
            code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", str(HERE / "features.py"), "--outer", str(o)])
            if code != 0:
                sys.exit(code)
        for h in R.halves(o, None, A):
            MF.sub_file(h)
        for q in [base] + halves:
            q.unlink(missing_ok=True)
        free = shutil.disk_usage(base.parent).free / 1e9
        log(f"fold {o}: 표본 파일만 남김 ({sum(q.stat().st_size for q in subs) / 1e9:.2f}GB), 여유 공간 {free:.0f}GB ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
