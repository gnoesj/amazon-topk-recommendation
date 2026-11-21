"""P 서브샘플 fold 6·7의 B 유저 L3AE-Qwen 새 후보 행 보충 (최상윤).

sean237333_sys3_build.py는 B 유저 새 후보를 평가 fold(42·1·2·3·4·5)에만 저장했으나, V10 제출의 P는 fold 42·1·2·3~7을 씀
→ 빠진 fold 6·7의 outputs/sean237333_FRl_o{o}_B.pkl을 같은 방식(같은 코드·관측 이력)으로 만듦.

    python .../sean237333_sys3_fill_b.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as FT  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_xfeat as XF  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_frc16 import Builder  # noqa: E402
from sean237333_sys3_build import new_b_path, new_targets  # noqa: E402

from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


def main() -> None:
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    st = XF.Static()
    Mb = FT.load_M()
    for o in (6, 7):
        if new_b_path(o).exists():
            continue
        tr, va = split_per_user(train, seed=o)
        users = np.sort(va["user_id"].unique())
        cx = XF.Ctx(tr, st)
        b = Builder(tr, Mb)
        ex = pd.concat([pd.read_pickle(h)[["user_id", "item_id"]] for h in R.halves(o, None, A)], ignore_index=True)
        b.target = new_targets(cx, ex["user_id"].to_numpy(), ex["item_id"].to_numpy(), users)
        N = FT.label(b.build(users), va)
        pd.to_pickle(N[~np.isin(N["user_id"].to_numpy(), A)].reset_index(drop=True), new_b_path(o))
        del b, cx, N, ex
        torch.cuda.empty_cache()
        log(f"fold {o} B 새 후보 저장 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
