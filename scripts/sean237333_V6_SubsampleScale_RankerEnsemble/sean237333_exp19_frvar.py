"""실험 19 (최상윤) — FREEDOM 설정 변형을 실제 랭커에서 검증. 일반 방법론 개선(순서 정보와 무관한 변경).

1차 거름(sean237333_freedom_v2.py, 단독 후보 평가)을 통과한 설정으로 FREEDOM을 fold마다 다시 학습(실험 14와 같은 방식:
그 fold 관측 이력 전체, 고정 에폭, 시드 고정)하고 랭커 feature로 넣는다.
  --mode replace : 기존 FREEDOM feature 3개(fr_s·fr_rank·fr_rpct)를 새 설정 것으로 교체
  --mode add     : 기존 3개 + 새 설정 3개(fr2_*) — 서로 다른 FREEDOM 모델의 feature 결합
랭커: 실험 14 xgbF와 같은 조건 (A × fold 42·1·2·3~7 전체 후보, 1,800 rounds, 시드 42·43·44). 기준 = 실험 14 xgbF 예측.
평가: B1 × fold 42·1·2 (+ --indep 이면 독립 fold 3·4·5, 기준 모델도 다시 예측).

    python .../sean237333_exp19_frvar.py --var d128 --mode add [--indep]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_freedom as FR  # noqa: E402
import sean237333_freedom_v2 as V2  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import ROUNDS, SEEDS, hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

TRAIN_FOLDS = E14.TRAIN_FOLDS
MDIR = OUTPUT_DIR / "sean237333_V6_exp19"
NEW2 = ["fr2_s", "fr2_rank", "fr2_rpct"]
SEED_VARS = {"seed1": ("base", 1)}       # 같은 설정·다른 시드 (모델 앙상블 효과만 보기)


def var_embed(var, o, train, M, E_st, gcache, epochs):
    cfg_name, seed = SEED_VARS.get(var, (var, 0))
    d = MDIR / f"emb_{var}"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"freedom_o{o}.pt"
    if not p.exists():
        t = time.time()
        cfg = V2.VARS[cfg_name]
        FR.P.clear()
        FR.P.update(V2.BASE_P)
        FR.P.update({k: x for k, x in cfg.items() if k in V2.BASE_P})
        V2.Freedom2.ig_layers = cfg.get("ig_layers", 1)
        FR.Freedom = V2.Freedom2
        g, Et = V2.graphs_for(M, E_st, cfg.get("knn", 10), cfg.get("mix", 0.5), gcache)
        tr, _ = split_per_user(train, seed=o)
        E14.EPOCHS = epochs
        U, I = E14.train_freedom(tr, {"text+attr": g}, Et, seed=seed)
        seen = tr.groupby("user_id")["item_id"].apply(np.array)
        torch.save({"U": U.half().cpu(), "I": I.half().cpu(),
                    "seen_u": np.repeat(seen.index.to_numpy(), seen.str.len()), "seen_i": np.concatenate(seen.to_numpy())}, p)
        FR.P.clear()
        FR.P.update(V2.BASE_P)
        log(f"  [{var}] FREEDOM fold {o} 학습 ({time.time() - t:.0f}s)")
    return torch.load(p, weights_only=False)


def featurize(F, base_emb, var_emb, mode):
    if mode == "add":
        F = E14.add_feats(F, var_emb)
        F = F.rename(columns=dict(zip(E14.NEW, NEW2)))
        return E14.add_feats(F, base_emb)
    return E14.add_feats(F, var_emb)


class It(xgb.DataIter):
    def __init__(self, paths, bembs, vembs, mode, feats, eval_users):
        self.paths, self.bembs, self.vembs, self.mode, self.feats, self.eval_users = paths, bembs, vembs, mode, feats, eval_users
        self.i = 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        assert not np.isin(F["user_id"].unique(), self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        F = featurize(F, self.bembs[self.i], self.vembs[self.i], self.mode)
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", required=True, choices=list(V2.VARS) + list(SEED_VARS))
    ap.add_argument("--mode", default="add", choices=["add", "replace"])
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--indep", action="store_true")
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    tag = f"{args.var}_{args.mode}"
    (MDIR / tag).mkdir(parents=True, exist_ok=True)
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    gcache = {}
    eval_folds = (42, 1, 2) + ((3, 4, 5) if args.indep else ())
    folds = sorted(set(TRAIN_FOLDS) | set(eval_folds), key=list(TRAIN_FOLDS + eval_folds).index)
    vembs = {o: var_embed(args.var, o, train, M, E_st, gcache, args.epochs) for o in folds}
    bembs = {o: E14.fold_embed(o, train, None, None) for o in folds}
    del gcache
    torch.cuda.empty_cache()
    paths = []
    for o in TRAIN_FOLDS:
        half = R.halves(o, None, A)[0]
        paths.append(half.with_name(half.stem + "pos.pkl"))
    feats0 = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    feats = feats0 + E14.NEW + (NEW2 if args.mode == "add" else [])
    log(f"[{tag}] feature {len(feats)}개 (임베딩 준비 {time.time() - t0:.0f}s)")
    models, dtr = [], None
    for sd in SEEDS:
        q = MDIR / tag / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(It(paths, [bembs[o] for o in TRAIN_FOLDS], [vembs[o] for o in TRAIN_FOLDS],
                                             args.mode, feats, usB), max_bin=R.XGB_PARAMS["max_bin"])
                log(f"  학습 행렬 {dtr.num_row():,}행 x {len(feats)}열 ({time.time() - t:.0f}s)")
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
            m.save_model(q)
            log(f"  seed {sd} 학습 ({time.time() - t:.0f}s)")
        models.append(m)
    del dtr
    base_models = None
    if args.indep:
        base_models = []
        for sd in SEEDS:
            m = xgb.Booster()
            m.load_model(E14.EDIR / f"xgb_seed{sd}.json")
            base_models.append(m)
    base_feats = feats0 + E14.NEW

    res = {}
    for o in eval_folds:
        F = R.load(R.halves(o, None, A)[1])
        F = F[np.isin(F["user_id"].to_numpy(), B1)].reset_index(drop=True)
        F = featurize(F, bembs[o], vembs[o], args.mode)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        pn = np.mean([R.predict(m, F, feats, ROUNDS) for m in models], axis=0)
        if o in (42, 1, 2):
            pb = np.load(E14.EDIR / f"predB1_o{o}.npy")
            assert len(pb) == len(F)
        else:
            Fb = F if args.mode == "add" else E14.add_feats(F.copy(), bembs[o])
            pb = np.mean([R.predict(m, Fb, base_feats, ROUNDS) for m in base_models], axis=0)
        hn, hb = hits(u, i, pn, gt1, B1), hits(u, i, pb, gt1, B1)
        grp = "주" if o in (42, 1, 2) else "독립"
        r = res.setdefault(grp, [np.zeros(len(B1)), np.zeros(len(B1)), np.zeros(len(B1))])
        r[0] += hn
        r[1] += hb
        r[2] += dd
        np.save(MDIR / tag / f"predB1_o{o}.npy", pn.astype(np.float32))
        log(f"  fold {o}: {tag} {hn.sum() / dd.sum():.5f} vs 실험 14 xgbF {hb.sum() / dd.sum():.5f}")
        del F
    for grp, (hn, hb, dd) in res.items():
        log(f"== {grp} fold: {tag} {hn.sum() / dd.sum():.5f} vs xgbF {hb.sum() / dd.sum():.5f}")
        paired(f"[{grp} fold] xgbF {tag} − xgbF (실험 14)", hn, hb, dd)
    if len(res) == 2:
        hn = res["주"][0] + res["독립"][0]
        hb = res["주"][1] + res["독립"][1]
        paired(f"[fold 6개 합산] xgbF {tag} − xgbF", hn, hb, res["주"][2] + res["독립"][2])
    np.savez(OUTPUT_DIR / f"sean237333_hits_exp19_{tag}.npz", B1=B1, **{f"{g}_{k}": v for g, (a, b, c) in res.items()
                                                                       for k, v in (("new", a), ("base", b), ("den", c))})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
