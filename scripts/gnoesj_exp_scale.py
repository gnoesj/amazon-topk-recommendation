"""실험: test feature 스케일 보정 (21단계) — 담당: gnoesj (최재성)

19단계 진단: 검증 feature는 이력 90%(tr), test feature는 100%로 만들어서 협업 점수가 test에서 1.11~1.16배 크다.
랭커는 검증 스케일로 학습했으므로 test에서 협업 후보를 과대평가하고 텍스트·BPR 출신 후보를 밀어낸다.
보정: 학습(검증 fold 42·1·2, 모두 90% 스케일)은 v5 그대로 두고, test feature만 분위 매핑으로 검증 분포에 맞춘다.
  test 값 x → test 안에서의 분위 p → 검증(fold 42 전체 후보)의 p 분위 값
fold 42 검증 유저와 test 유저는 거의 같은 유저 집합이라 분포 차이는 이력 90%/100% 차이에서만 온다.
유저 안 순위(r_)·표준화(z_) feature는 스케일과 무관하므로 그대로 둔다.
로컬 점수는 v5와 같고(학습·검증 동일), 효과는 LB로 확인한다. 대조군: v5 fold3 제출 (LB 0.07725).

    python scripts/gnoesj_exp_scale.py
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import gnoesj_ranker as R  # noqa: E402
from gnoesj_diag_gap import SRC, add_src, top20  # noqa: E402
from gnoesj_exp_harness import log, record, train  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

A3 = dict(num_leaves=31, min_child_samples=300, feature_fraction=0.9, lambda_l2=10.0, learning_rate=0.03)
BEST_IT = 1258  # v5 fold3 검증 best_iteration (17단계)


def qmap(x, ref_sorted):
    """x의 자기 분포 안 분위(동점은 가운데) → ref 분포의 같은 분위 값."""
    xs = np.sort(x)
    p = (np.searchsorted(xs, x, "left") + np.searchsorted(xs, x, "right")) / (2 * len(x))
    return np.interp(p, np.linspace(0, 1, len(ref_sorted)), ref_sorted).astype(np.float32)


def main():
    F42 = pd.read_pickle(OUTPUT_DIR / "gnoesj_F_s42_c150_v5.pkl")
    feats = [c for c in F42.columns if c not in R.DROP and "clip" not in c.split("_")]
    mapped = [c for c in feats if not c.startswith(("r_", "z_"))]
    rng = np.random.default_rng(0)
    sample = rng.choice(len(F42), min(3_000_000, len(F42)), replace=False)
    ref = {c: np.sort(F42[c].to_numpy()[sample]) for c in mapped}
    full = pd.concat([R.with_pos(F42)] + [pd.read_pickle(OUTPUT_DIR / f"gnoesj_F_s{s}_c150_v5.pkl") for s in (1, 2)])
    del F42
    gc.collect()
    ds = lgb.Dataset(full[feats], full["y"]).construct()
    del full
    gc.collect()
    log(f"제출용 재학습: v5 + A3, {int(BEST_IT * 1.1)} rounds, 시드 3개")
    ms = [lgb.train({**R.PARAMS, **A3, "seed": 42 + k}, ds, int(BEST_IT * 1.1)) for k in range(3)]
    del ds
    gc.collect()

    Ft = pd.read_pickle(OUTPUT_DIR / "gnoesj_Ft_c150_v5.pkl")
    for name, fix in [("보정 전", False), ("보정 후", True)]:
        X = Ft[feats].copy()
        if fix:
            for c in mapped:
                X[c] = qmap(X[c].to_numpy(), ref[c])
        Ft["pred"] = np.mean([m.predict(X) for m in ms], axis=0)
        del X
        T = top20(add_src(Ft.copy()))
        log(f"[{name}] test top-20 중 새 출신 {T['new_only'].mean():.4f} (검증 B 0.1298)  "
            + "  ".join(f"in_{k}={T[f'in_{k}'].mean():.3f}" for k in SRC))
        record(name=f"[스케일 보정] {name} test top20 새 출신 비율", value=round(float(T["new_only"].mean()), 4))
        del T
        gc.collect()
    path = save_submission(R.top_k(Ft, "pred"), load_test_users(), "gnoesj_exp_scale_v5qmap",
                           seen=user_item_sets(train))
    record(name="[제출 파일] gnoesj_exp_scale_v5qmap", path=str(path))


if __name__ == "__main__":
    main()
