"""d128 FREEDOM 후보 추가용 데이터 (최상윤) — V9 조건(fold 16개)에서 후보 출처 실험. 일반 방법론 (순서 정보 무관).

새 출처: d128 FREEDOM(실험 19 임베딩, 그 fold 관측 이력) 상위 50·100 중 기존 후보(유저당 약 647개) 밖 상품.
새 후보 행의 feature는 같은 FeatureBuilderV3(같은 fold 관측 이력·시드)로 계산 (실험 16의 sean237333_frcand.py와 같은 방식).
비트: BIT_D50 = 1<<21 (상위 50), BIT_D100 = 1<<22 (상위 100).

출력 (재생성 가능한 중간 파일):
  outputs/sean237333_FRd_o{o}.pkl          : 새 후보 행 (그 fold의 '정답 있는 유저' 전체, A·B 모두) — 학습(A)·평가(B1)용
  outputs/sean237333_F16c_o{o}_Asub20.pkl  : 학습 표본 = (기존 후보 + 새 후보 상위 100) A 유저 정답 유저 행,
        순위 feature(r_, z_)·기존 FREEDOM feature·d128 FREEDOM feature(fr2_*)는 합친 후보 안에서 다시 계산,
        fr_new(새 후보 표시), 정답 전부 + 오답 20% (시드 = 파일 이름 crc32). 학습 때 상위 50/100은 비트로 고름.
  기존 fold(42·1·2·3~7): 기존 후보 = 원본 절반 파일, 새 fold(8~15): FeatureBuilderV3로 기존 후보 재생성(실험 20에서 재현 검사 통과).

    python .../sean237333_frc16.py
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as FT  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp19_frvar as X19  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, NEG_RATE, OLD_FOLDS  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

BIT_D50, BIT_D100 = 1 << 21, 1 << 22
TOPN = 100
VAR = "d128"


def frd_path(o):
    return OUTPUT_DIR / f"sean237333_FRd_o{o}.pkl"


def f16c_path(o):
    return OUTPUT_DIR / f"sean237333_F16c_o{o}_Asub20.pkl"


class Builder(FT.FeatureBuilderV3):
    """target이 None이면 원래 후보, 있으면 지정한 (유저, 상품)만 내보냄."""
    target = None

    def _scores(self, ub, Xb):
        self._ub = ub
        return super()._scores(ub, Xb)

    def _select(self, S, seen_r, seen_c):
        if self.target is None:
            return super()._select(S, seen_r, seen_c)
        src = np.zeros((len(self._ub), N_ITEMS), np.uint32)
        for j, u in enumerate(self._ub):
            t = self.target.get(int(u))
            if t is not None:
                src[j, t[0]] = t[1]
        src[seen_r, seen_c] = 0
        return src


def new_targets(emb, tr, ex_u, ex_i, users):
    """d128 FREEDOM 상위 TOPN(이미 본 상품 제외) 중 기존 후보 밖 → {유저: (상품, 비트)}."""
    U, I = emb["U"].cuda().float(), emb["I"].cuda().float()
    seen = torch.zeros(len(U), N_ITEMS, dtype=torch.bool)
    seen[torch.from_numpy(tr["user_id"].to_numpy().astype(np.int64)), torch.from_numpy(tr["item_id"].to_numpy().astype(np.int64))] = True
    exist = torch.zeros(len(U), N_ITEMS, dtype=torch.bool)
    exist[torch.from_numpy(ex_u.astype(np.int64)), torch.from_numpy(ex_i.astype(np.int64))] = True
    target = {}
    bits_all = np.where(np.arange(TOPN) < 50, BIT_D50 | BIT_D100, BIT_D100).astype(np.uint32)
    for a in range(0, len(users), 2048):
        ub = torch.from_numpy(users[a:a + 2048].astype(np.int64))
        S = (U[ub.cuda()] @ I.T).masked_fill(seen[ub].cuda(), -torch.inf)
        top = torch.topk(S, TOPN, dim=1).indices.cpu()
        exb = exist[ub]
        for j, u in enumerate(ub.tolist()):
            it = top[j].numpy()
            keep = ~exb[j, it].numpy()
            if keep.any():
                target[u] = (it[keep], bits_all[keep])
    del U, I
    torch.cuda.empty_cache()
    return target


def make_train(o, base_A, new_A, emb_base, emb_var):
    """A 정답 유저: 기존 + 새 후보 → 순위·FREEDOM feature 다시 계산 → fr_new → 표본."""
    users = np.unique(base_A.loc[base_A["y"] == 1, "user_id"].to_numpy())
    base_A = base_A[np.isin(base_A["user_id"].to_numpy(), users)]
    new_A = new_A[np.isin(new_A["user_id"].to_numpy(), users)]
    F = pd.concat([base_A, new_A[base_A.columns.intersection(new_A.columns)]], ignore_index=True)
    F = FT.add_rank_features(F, R.RANKED)
    F = X19.featurize(F, emb_base, emb_var, "add")
    F["fr_new"] = ((F["src"].to_numpy().astype(np.int64) & (BIT_D50 | BIT_D100)) != 0).astype(np.float32)
    n = len(F)
    name = f16c_path(o).stem
    keep = (F["y"].to_numpy() == 1) | (np.random.default_rng(zlib.crc32(name.encode())).random(len(F)) < NEG_RATE)
    F = F[keep].reset_index(drop=True)
    pd.to_pickle(F, f16c_path(o))
    nn_ = F["fr_new"].to_numpy() == 1
    log(f"  {f16c_path(o).name}: {n:,} → {len(F):,}행 (새 후보 {int(nn_.sum()):,}행, 정답 {int(F['y'].sum()):,} 중 새 후보 {int(F.loc[nn_, 'y'].sum()):,})")


def main() -> None:
    t0 = time.time()
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    M = None
    for o in ALL_FOLDS:
        if frd_path(o).exists() and f16c_path(o).exists():
            continue
        t = time.time()
        tr, va = split_per_user(train, seed=o)
        users = np.sort(va["user_id"].unique())
        emb_var = X19.var_embed(VAR, o, train, None, None, {}, 90)
        emb_base = E14.fold_embed(o, train, None, None)
        if M is None:
            M = FT.load_M()
        b = Builder(tr, M)
        if o in OLD_FOLDS:
            ex = [pd.read_pickle(h)[["user_id", "item_id"]] for h in R.halves(o, None, A)]
            ex = pd.concat(ex, ignore_index=True)
            half = R.halves(o, None, A)[0]
            base_A = pd.read_pickle(half.with_name(half.stem + "pos.pkl"))   # A 정답 유저 전체 후보 (순위 feature 포함)
            base_A = base_A.drop(columns=[c for c in base_A.columns if c.startswith(("r_", "z_"))])
        else:
            base = FT.label(b.build(users), va)                              # 기존 후보 재생성 (A·B 모두)
            ex = base[["user_id", "item_id"]]
            base_A = base[np.isin(base["user_id"].to_numpy(), A)].reset_index(drop=True)
        log(f"  fold {o}: 기존 후보 {len(ex):,}행 ({time.time() - t:.0f}s)")
        target = new_targets(emb_var, tr, ex["user_id"].to_numpy(), ex["item_id"].to_numpy(), users)
        n50 = sum(int(((v[1] & BIT_D50) != 0).sum()) for v in target.values())
        n100 = sum(len(v[0]) for v in target.values())
        log(f"  fold {o}: d128 새 후보 상위 50 중 {n50 / len(users):.1f}개/유저, 상위 100 중 {n100 / len(users):.1f}개/유저")
        b.target = target
        N = FT.label(b.build(users), va)
        pd.to_pickle(N, frd_path(o))
        log(f"  {frd_path(o).name}: {len(N):,}행, 정답 {int(N['y'].sum()):,} (상위 50 {int(N.loc[(N['src'].to_numpy().astype(np.int64) & BIT_D50) != 0, 'y'].sum()):,})")
        make_train(o, base_A, N[np.isin(N["user_id"].to_numpy(), A)], emb_base, emb_var)
        del b, N, base_A, ex
        torch.cuda.empty_cache()
        log(f"fold {o} 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
