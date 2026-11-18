"""실험 16 (최상윤) — FREEDOM을 후보 출처로 추가 (상위 N 중 기존 후보 밖), 랭커 재학습 후 순수 Recall@20 비교.

후보 행: sean237333_frcand.py가 만든 outputs/sean237333_FRc_o{o}.pkl (fr_50 ⊂ fr_100 비트, 같은 FeatureBuilderV3로 계산).
학습: 실험 14와 같은 조건(A 유저 × fold 42·1·2·3~7, 오답 전부, 1,800 rounds, 시드 42·43·44, FREEDOM feature 3개)에
      새 후보 행을 더하고, 순위 feature(r_, z_)와 fr_rpct를 '새 후보 포함 전체 후보' 안에서 다시 계산.
      출처 표시 feature 1개 추가: fr_new = 1(FREEDOM으로만 들어온 후보) / 0 (VX 실험의 한계였던 '새 후보 표시 없음' 보완).
평가: B1 × fold 42·1·2, 후보 = 기존 + 새 후보. 기준 = 실험 14 xgbF(같은 학습 조건, 기존 후보만) — 짝 비교.
      기존 정답이 top-20에서 밀려난 손실과 새 후보가 top-20에 들어 맞힌 이득을 따로 셈.

    python .../sean237333_exp16_frcand.py --n 50
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
from features import add_rank_features  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_frcand import BIT_FR50, BIT_FR100, out_path  # noqa: E402
from sean237333_local import ROUNDS, SEEDS, hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

TRAIN_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
EVAL_FOLDS = (42, 1, 2)
MDIR = OUTPUT_DIR / "sean237333_V6_exp16"


def with_new(half_path, o, users, n, emb):
    """절반 파일(해당 유저만) + 새 후보 행 → 순위 feature 재계산 → FREEDOM feature → fr_new."""
    F = pd.read_pickle(half_path)
    F = F[np.isin(F["user_id"].to_numpy(), users)]
    N = pd.read_pickle(out_path(o))
    bit = BIT_FR50 if n == 50 else BIT_FR100
    N = N[np.isin(N["user_id"].to_numpy(), users) & ((N["src"].to_numpy().astype(np.int64) & bit) != 0)]
    F = pd.concat([F, N[F.columns]], ignore_index=True)
    F = add_rank_features(F, R.RANKED)
    F = E14.add_feats(F, emb)
    F["fr_new"] = ((F["src"].to_numpy().astype(np.int64) & (BIT_FR50 | BIT_FR100)) != 0).astype(np.float32)
    return F, len(N)


def train_part(o, A, n, emb):
    p = MDIR / f"trainA_o{o}_n{n}.pkl"
    if not p.exists():
        t = time.time()
        F, k = with_new(R.halves(o, None, A)[0], o, A, n, emb)
        F = R.with_pos(F).reset_index(drop=True)
        pd.to_pickle(F, p)
        log(f"  학습 파일 fold {o}: {len(F):,}행 (새 후보 {k:,}행 추가, 정답 {int(F['y'].sum()):,}) ({time.time() - t:.0f}s)")
    return p


class It(xgb.DataIter):
    def __init__(self, paths, feats, eval_users):
        self.paths, self.feats, self.eval_users, self.i = paths, feats, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        assert not np.isin(F["user_id"].unique(), self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, choices=[50, 100])
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    MDIR.mkdir(exist_ok=True)
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    embs = {o: E14.fold_embed(o, train, None, None) for o in TRAIN_FOLDS}
    paths = [train_part(o, A, args.n, embs[o]) for o in TRAIN_FOLDS]
    feats0 = R.feats_of(pd.read_pickle(R.halves(42, None, A)[0].with_name("kwonyeonghun_F9_o42_Apos.pkl")).iloc[:5], "raw")
    feats = feats0 + E14.NEW + ["fr_new"]
    d = MDIR / f"xgb_n{args.n}"
    d.mkdir(exist_ok=True)
    models, dtr = [], None
    for sd in SEEDS:
        q = d / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(It(paths, feats, usB), max_bin=R.XGB_PARAMS["max_bin"])
                log(f"  학습 행렬 {dtr.num_row():,}행 x {len(feats)}열 ({time.time() - t:.0f}s)")
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
            log(f"  seed {sd} 학습 ({time.time() - t:.0f}s)")
        models.append(m)
    del dtr

    h_new, h_base, den = np.zeros(len(B1)), np.zeros(len(B1)), np.zeros(len(B1))
    gain = loss = new_hits = 0
    for o in EVAL_FOLDS:
        F, k = with_new(R.halves(o, None, A)[1], o, B1, args.n, embs[o])
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        pn = np.mean([R.predict(m, F, feats, ROUNDS) for m in models], axis=0)
        # 기준: 실험 14 xgbF 예측(기존 후보 순서) — 기존 후보 행은 F 앞부분에 같은 순서로 있음
        old = F["fr_new"].to_numpy() == 0
        pb = np.load(E14.EDIR / f"predB1_o{o}.npy")
        assert old.sum() == len(pb), "기존 후보 수 불일치"
        hn = hits(u, i, pn, gt1, B1)
        hb = hits(u[old], i[old], pb, gt1, B1)
        rec_n, rec_b = R.top_k(u, i, pn), R.top_k(u[old], i[old], pb)
        newset = set(zip(u[~old].tolist(), i[~old].tolist()))
        for x in B1:
            a, b = set(rec_n.get(int(x), [])) & gt1[x], set(rec_b.get(int(x), [])) & gt1[x]
            new_hits += sum((int(x), it) in newset for it in a)
            gain += len(a - b)
            loss += len(b - a)
        log(f"  fold {o}: 새 후보 {k / len(B1):.1f}개/유저 | 새 후보 포함 {hn.sum() / dd.sum():.5f} vs 실험 14 {hb.sum() / dd.sum():.5f}")
        h_new += hn
        h_base += hb
        den += dd
        np.save(MDIR / f"predB1_o{o}_n{args.n}.npy", pn.astype(np.float32))
        del F
    log(f"== 3-fold: FREEDOM 후보 top{args.n} 추가 {h_new.sum() / den.sum():.5f} vs 실험 14 {h_base.sum() / den.sum():.5f}")
    log(f"  top-20 적중 변화: 새로 맞힘 {gain:,} (그중 새 후보 {new_hits:,}), 잃음 {loss:,}, 순 {gain - loss:+,}")
    paired(f"FREEDOM 후보 top{args.n} − 실험 14 xgbF", h_new, h_base, den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_exp16_n{args.n}.npz", B1=B1, den=den, new=h_new, base=h_base)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
