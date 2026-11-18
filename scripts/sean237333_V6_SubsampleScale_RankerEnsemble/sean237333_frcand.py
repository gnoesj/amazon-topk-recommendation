"""FREEDOM 후보 행 생성 (최상윤) — 기존 후보(V3 17개 출처, 유저당 약 647개)에 없는 FREEDOM 상위 후보의 feature만 계산.

fold 전체를 다시 만들지 않고(디스크·시간 절약), 같은 FeatureBuilderV3(같은 fold 관측 이력, 같은 시드)로
'새 후보 행'만 계산해 별도 파일로 저장한다. 불러올 때 기존 절반 파일과 합친 뒤 순위 feature(r_, z_)를 다시 계산.
  새 출처: fr_50 = FREEDOM 상위 50 중 기존 후보 밖, fr_100 = 상위 100 중 기존 후보 밖 (fr_50 ⊂ fr_100)
  FREEDOM 임베딩: 실험 14에서 fold별 관측 이력 전체로 학습한 것 그대로 (제출용 test는 V8 제출에서 학습한 것)
재현성 검사: 유저 500명의 기존 후보 행을 같은 방식으로 다시 계산해 저장된 값과 비교 (feature별 최대 상대 오차 기록).
출력: outputs/sean237333_FRc_o{o}.pkl (fold), outputs/sean237333_FRc_test.pkl (제출용)

    python .../sean237333_frcand.py --outer 42      # 또는 --test
"""
import argparse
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
from gnoesj_features import log  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

BIT_FR50, BIT_FR100, BIT_CHECK = 1 << 17, 1 << 18, 1 << 20
TOPN = 100
N_CHECK = 500


def out_path(outer):
    return OUTPUT_DIR / ("sean237333_FRc_test.pkl" if outer is None else f"sean237333_FRc_o{outer}.pkl")


def emb_path(outer):
    return OUTPUT_DIR / ("sean237333_V8/freedom_test.pt" if outer is None else f"sean237333_V6_exp14/freedom_o{outer}.pt")


class Builder(FT.FeatureBuilderV3):
    """지정한 (유저, 상품) 쌍만 후보로 내보내는 FeatureBuilderV3. target: 유저 → (상품 배열, 비트 배열)."""

    def set_target(self, target):
        self.target = target

    def _scores(self, ub, Xb):
        self._ub = ub
        return super()._scores(ub, Xb)

    def _select(self, S, seen_r, seen_c):
        src = np.zeros((len(self._ub), N_ITEMS), np.uint32)
        for j, u in enumerate(self._ub):
            t = self.target.get(int(u))
            if t is not None:
                src[j, t[0]] = t[1]
        src[seen_r, seen_c] = 0
        return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=None)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    outer = None if args.test else args.outer
    out = out_path(outer)
    if out.exists():
        log(f"이미 있음: {out.name}")
        return
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    if outer is None:
        tr, va, users = train, None, np.sort(test_users)
    else:
        tr, va = split_per_user(train, seed=outer)
        users = np.sort(va["user_id"].unique())

    # 기존 후보 (A·B 절반 파일의 user_id·item_id)
    ex = []
    for half in R.halves(outer, None, A):
        F = pd.read_pickle(half)
        ex.append(F[["user_id", "item_id"]].copy())
        del F
    ex = pd.concat(ex, ignore_index=True)
    log(f"기존 후보 {len(ex):,}행 ({time.time() - t0:.0f}s)")

    # FREEDOM 상위 TOPN (이미 본 상품 제외) 중 기존 후보 밖
    emb = torch.load(emb_path(outer), weights_only=False)
    U, I = emb["U"].cuda().float(), emb["I"].cuda().float()
    seen = torch.zeros(len(U), N_ITEMS, dtype=torch.bool)
    seen[torch.from_numpy(tr["user_id"].to_numpy().astype(np.int64)), torch.from_numpy(tr["item_id"].to_numpy().astype(np.int64))] = True
    exist = torch.zeros(len(U), N_ITEMS, dtype=torch.bool)
    exist[torch.from_numpy(ex["user_id"].to_numpy().astype(np.int64)), torch.from_numpy(ex["item_id"].to_numpy().astype(np.int64))] = True
    target, n_new50, n_new100 = {}, 0, 0
    for a in range(0, len(users), 2048):
        ub = torch.from_numpy(users[a:a + 2048].astype(np.int64))
        S = (U[ub.cuda()] @ I.T).masked_fill(seen[ub].cuda(), -torch.inf)
        top = torch.topk(S, TOPN, dim=1).indices.cpu()
        ex_b = exist[ub]
        for j, u in enumerate(ub.tolist()):
            it = top[j].numpy()
            keep = ~ex_b[j, it].numpy()
            bits = np.where(np.arange(TOPN) < 50, BIT_FR50 | BIT_FR100, BIT_FR100).astype(np.uint32)
            if keep.any():
                target[u] = (it[keep], bits[keep])
                n_new50 += int((keep & (np.arange(TOPN) < 50)).sum())
                n_new100 += int(keep.sum())
    del U, I, S
    torch.cuda.empty_cache()
    log(f"FREEDOM 새 후보: 상위 50 중 {n_new50 / len(users):.1f}개/유저, 상위 100 중 {n_new100 / len(users):.1f}개/유저")

    # 재현성 검사용: 유저 500명의 기존 후보 행도 함께 계산
    chk_users = np.random.default_rng(7).choice(users, N_CHECK, replace=False)
    exc = ex[ex["user_id"].isin(chk_users)]
    for u, g in exc.groupby("user_id"):
        it, bits = target.get(int(u), (np.array([], np.int64), np.array([], np.uint32)))
        target[int(u)] = (np.r_[it, g["item_id"].to_numpy()], np.r_[bits, np.full(len(g), BIT_CHECK, np.uint32)])
    del ex, exist

    M = FT.load_M()
    t = time.time()
    b = Builder(tr, M)
    b.set_target(target)
    log(f"FeatureBuilderV3 준비 ({time.time() - t:.0f}s)")
    F = b.build(users)
    if va is not None:
        F = FT.label(F, va)
    chk = F[(F["src"].to_numpy() & BIT_CHECK) != 0]
    F = F[(F["src"].to_numpy() & BIT_CHECK) == 0].reset_index(drop=True)

    # 재현성 비교
    stored = []
    for half in R.halves(outer, None, A):
        G = pd.read_pickle(half)
        stored.append(G[np.isin(G["user_id"].to_numpy(), chk_users)])
        del G
    stored = pd.concat(stored).set_index(["user_id", "item_id"])
    chk = chk.set_index(["user_id", "item_id"]).reindex(stored.index)
    cols = [c for c in stored.columns if c not in ("src", "y") and c in chk.columns]
    diff = {}
    for c in cols:
        a_, b_ = stored[c].to_numpy(np.float64), chk[c].to_numpy(np.float64)
        m = np.isfinite(a_) & np.isfinite(b_)
        scale = np.nanstd(a_) + 1e-12
        diff[c] = float(np.max(np.abs(a_[m] - b_[m])) / scale) if m.any() else 0.0
    D = pd.Series(diff).sort_values(ascending=False)
    log(f"재현성 검사 ({len(stored):,}행): 최대 오차/표준편차 상위 8 — " + ", ".join(f"{k}={v:.2e}" for k, v in D.head(8).items()))
    log(f"  오차/표준편차 > 1e-3 인 feature {int((D > 1e-3).sum())}개 / {len(D)}개")

    pd.to_pickle(F, out)
    log(f"저장: {out.name} {len(F):,}행 (유저당 {len(F) / len(users):.1f}개)"
        + (f", 정답 {int(F['y'].sum()):,}개" if "y" in F else "") + f" ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
