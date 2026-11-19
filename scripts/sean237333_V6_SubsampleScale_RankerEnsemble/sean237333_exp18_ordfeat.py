"""실험 18 (최상윤) — [순서 정보] 새 순서 feature를 실제 랭커에 추가 (소규모 랭커 확인).

교수님 공지 범위(순서 정보를 특징으로 활용) 안의 실험, 일반 방법론 개선과 따로 기록.
근거: 진단 4단계 재정렬기(sean237333_ordprobe2.py)에서 +0.57~0.71% (P≈0.05), 단 재정렬기 자체가 V9보다 낮아 근거가 약함.
새 feature (기존 ord_cnt*·ord_w30와 다른 정보만):
  rord : ord_w30·ord_cnt3의 유저 안 순위(r_)·최댓값 정규화(z_) — 기존 r_·z_ 대상에 순서 점수가 없었음
  coh  : 유저 단위 이웃 일관성 — ±1·3·10 이웃 중 관측 상품을 공유한 비율·평균 공유 수 (그 fold 관측 이력만)
조건: 실험 14 xgbF와 같음 (A 유저 × fold 42·1·2·3~7 전체 후보, 1,800 rounds, 시드 42·43·44, FREEDOM feature 3개).
기준: 실험 14 xgbF 예측(predB1_o{o}.npy) — 같은 학습 조건에서 새 feature만 다름. 평가 B1 × fold 42·1·2, 짝 비교.

    python .../sean237333_exp18_ordfeat.py --set rord      # 또는 cohrord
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
from gnoesj_features import load_block_rank, log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import ROUNDS, SEEDS, hits, setup, split_b  # noqa: E402
from sean237333_ordprobe2 import COH_W, coherence  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

TRAIN_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
EVAL_FOLDS = (42, 1, 2)
MDIR = OUTPUT_DIR / "sean237333_V6_exp18"
RORD = ["r_ord_w30", "z_ord_w30", "r_ord_cnt3", "z_ord_cnt3"]
COH = [f"coh_share{w}" for w in COH_W] + [f"coh_ov{w}" for w in COH_W]
SETS = {"rord": RORD, "cohrord": RORD + COH, "coh": COH}


def add_new(F, coh):
    g = F.groupby("user_id", sort=False)
    for k in ("ord_w30", "ord_cnt3"):
        F[f"r_{k}"] = g[k].rank(ascending=False, method="average").astype(np.float32)
        F[f"z_{k}"] = (F[k] / (g[k].transform("max") + 1e-9)).astype(np.float32)
    return F.join(coh, on="user_id")


class It(xgb.DataIter):
    def __init__(self, paths, embs, cohs, feats, eval_users):
        self.paths, self.embs, self.cohs, self.feats, self.eval_users, self.i = paths, embs, cohs, feats, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        assert not np.isin(F["user_id"].unique(), self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        F = add_new(E14.add_feats(F, self.embs[self.i]), self.cohs[self.i])
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="rord", choices=list(SETS))
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    MDIR.mkdir(exist_ok=True)
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    rank = load_block_rank()
    embs, cohs, splits = {}, {}, {}
    for o in TRAIN_FOLDS:
        tr, va = split_per_user(train, seed=o)
        embs[o] = E14.fold_embed(o, train, None, None)
        cohs[o] = coherence(tr, np.union1d(A, B1), rank)
        splits[o] = va if o in EVAL_FOLDS else None
    log(f"이웃 일관성·FREEDOM 임베딩 준비 ({time.time() - t0:.0f}s)")
    paths = []
    for o in TRAIN_FOLDS:
        half = R.halves(o, None, A)[0]
        paths.append(half.with_name(half.stem + "pos.pkl"))
    feats0 = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    feats = feats0 + E14.NEW + SETS[args.set]
    log(f"feature {len(feats0)}개 + FREEDOM {len(E14.NEW)}개 + 새 순서 feature {len(SETS[args.set])}개 ({args.set})")
    d = MDIR / args.set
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
                dtr = xgb.QuantileDMatrix(It(paths, [embs[o] for o in TRAIN_FOLDS], [cohs[o] for o in TRAIN_FOLDS], feats, usB),
                                          max_bin=R.XGB_PARAMS["max_bin"])
                log(f"  학습 행렬 {dtr.num_row():,}행 x {len(feats)}열 ({time.time() - t:.0f}s)")
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
            log(f"  seed {sd} 학습 ({time.time() - t:.0f}s)")
        models.append(m)
    del dtr
    imp = pd.Series(models[0].get_score(importance_type="gain"))
    imp.index = [feats[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k for k in imp.index]
    imp = imp.sort_values(ascending=False)
    rk = {k: j + 1 for j, k in enumerate(imp.index)}
    log("  새 feature gain 순위: " + ", ".join(f"{k} {rk.get(k, '-')}위" for k in SETS[args.set]) + f" (전체 {len(imp)}개)")

    h_new, h_base, den = np.zeros(len(B1)), np.zeros(len(B1)), np.zeros(len(B1))
    for o in EVAL_FOLDS:
        F = R.load(R.halves(o, None, A)[1])
        F = F[np.isin(F["user_id"].to_numpy(), B1)].reset_index(drop=True)
        F = add_new(E14.add_feats(F, embs[o]), cohs[o])
        gt = gt_from_df(splits[o])
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        pn = np.mean([R.predict(m, F, feats, ROUNDS) for m in models], axis=0)
        pb = np.load(E14.EDIR / f"predB1_o{o}.npy")
        assert len(pb) == len(F), "기준 예측과 행 수 불일치"
        hn, hb = hits(u, i, pn, gt1, B1), hits(u, i, pb, gt1, B1)
        log(f"  fold {o}: 새 순서 feature {hn.sum() / dd.sum():.5f} vs 실험 14 xgbF {hb.sum() / dd.sum():.5f}")
        h_new += hn
        h_base += hb
        den += dd
        np.save(MDIR / f"predB1_o{o}_{args.set}.npy", pn.astype(np.float32))
        del F
    log(f"== 3-fold: +{args.set} {h_new.sum() / den.sum():.5f} vs 실험 14 xgbF {h_base.sum() / den.sum():.5f}")
    paired(f"[순서] xgbF + {args.set} − xgbF (실험 14)", h_new, h_base, den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_exp18_{args.set}.npz", B1=B1, den=den, new=h_new, base=h_base)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
