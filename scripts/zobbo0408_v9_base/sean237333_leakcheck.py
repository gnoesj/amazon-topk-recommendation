"""데이터 누수 자동 점검 (최상윤) — 캐시된 fold feature 파일이 계획대로 만들어졌는지 실제 데이터로 확인합니다.

    python .../sean237333_leakcheck.py            # fold 42 · 1 · 2 · test 전부
    python .../sean237333_leakcheck.py 42         # 특정 fold만

점검 항목 (하나라도 실패하면 AssertionError로 멈춤)
  [분할]   tr과 va가 겹치지 않음 / 유저마다 va가 1개 이상, tr이 1개 이상
  [후보]   후보 (user, item) 중 그 fold의 관측 이력(tr)에 있는 쌍이 없음 (이미 본 상품 제외)
  [라벨]   y=1인 쌍은 모두 va에 있음 / va 중 후보에 들어간 쌍은 모두 y=1
  [feature] i_pop = log1p(tr에서의 상품 등장 수), u_n = tr에서의 유저 이력 수
           → 인기도·이력 통계가 숨긴 정답 없이 tr만으로 계산됐는지 (전체 train으로 계산했다면 정답 상품에서 값이 달라짐)
  [test]   후보 중 전체 train에 있는 쌍이 없음 / u_n = 전체 train 이력 수
다른 유저의 관측 이력을 CF·후보 생성에 쓰는 것은 정상이며 점검 대상이 아닙니다.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import fold_path  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import N_ITEMS, N_USERS  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


def keys(u, i):
    return np.asarray(u, np.int64) * N_ITEMS + np.asarray(i, np.int64)


def check_frame(F, tr, va, name):
    fk = keys(F["user_id"], F["item_id"])
    trk = keys(tr["user_id"], tr["item_id"])
    # [후보] 관측 이력에 있는 쌍이 후보에 없어야 함
    n_seen = int(np.isin(fk, trk).sum())
    assert n_seen == 0, f"[{name}] 후보 중 관측 이력에 있는 쌍 {n_seen}개"
    # [feature] i_pop, u_n이 tr로 계산됐는지
    pop = np.bincount(tr["item_id"], minlength=N_ITEMS)
    un = np.bincount(tr["user_id"], minlength=N_USERS)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(F), min(2_000_000, len(F)), replace=False)
    ip = F["i_pop"].to_numpy()[idx]
    exp_ip = np.log1p(pop[F["item_id"].to_numpy()[idx]]).astype(np.float32)
    assert np.allclose(ip, exp_ip, atol=1e-5), f"[{name}] i_pop이 관측 이력 기준 인기도와 다름 (최대 차이 {np.abs(ip - exp_ip).max():.4g})"
    uu = F["user_id"].to_numpy()[idx]
    assert np.array_equal(F["u_n"].to_numpy()[idx].astype(np.int64), un[uu]), f"[{name}] u_n이 관측 이력 수와 다름"
    if va is not None:
        vak = keys(va["user_id"], va["item_id"])
        y = F["y"].to_numpy()
        assert np.isin(fk[y == 1], vak).all(), f"[{name}] y=1인데 va에 없는 쌍 존재"
        in_cand = np.isin(vak, fk)
        assert int(in_cand.sum()) == int((y == 1).sum()), f"[{name}] va 중 후보에 든 쌍 수와 y=1 수가 다름"
        # 정답 상품에서 i_pop이 전체 train 기준이 아니라 tr 기준인지 (전체 기준이면 정답 상품마다 +1 이상 차이)
        pos = F[y == 1]
        if len(pos):
            exp = np.log1p(pop[pos["item_id"].to_numpy()]).astype(np.float32)
            assert np.allclose(pos["i_pop"].to_numpy(), exp, atol=1e-5), f"[{name}] 정답 상품의 i_pop이 숨긴 정답을 포함해 계산됨"
        log(f"  [{name}] 통과: 후보 {len(F):,}행, 관측 이력과 겹침 0, y=1 {int(y.sum()):,}개 모두 va에 있음, "
            f"va 후보 포함률 {in_cand.mean():.4f}, i_pop·u_n = tr 기준")
    else:
        log(f"  [{name}] 통과: 후보 {len(F):,}행, 전체 train과 겹침 0, i_pop·u_n = 전체 train 기준")


def main():
    targets = [int(x) if x != "test" else None for x in sys.argv[1:]] or [42, 1, 2, None]
    train = load_train()
    t0 = time.time()
    for outer in targets:
        path = fold_path(outer)
        if not path.exists():
            log(f"  건너뜀 (파일 없음): {path.name}")
            continue
        F = pd.read_pickle(path)[["user_id", "item_id", "i_pop", "u_n"] + (["y"] if outer is not None else [])]
        if outer is None:
            check_frame(F, train, None, "test")
        else:
            tr, va = split_per_user(train, seed=outer)
            assert not np.isin(keys(tr["user_id"], tr["item_id"]), keys(va["user_id"], va["item_id"])).any(), "tr과 va가 겹침"
            assert va.groupby("user_id").size().min() >= 1 and tr.groupby("user_id").size().min() >= 1
            check_frame(F, tr, va, f"fold {outer}")
        del F
    log(f"누수 점검 완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
