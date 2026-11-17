"""2단계 랭커 VX — 담당: kwonyeonghun (권영훈)

문제: 랭커는 '이력 90%로 만든 feature'로 배우고 '이력 100%로 만든 feature'에 적용된다 (최재성 19~21단계).
      합으로 계산되는 협업 점수가 적용 때 약 1.1배 커져서, 새 출처 후보가 top-20에서 밀려난다.

[nested] 이 상황을 로컬에서 재현해 해결 방법을 비교한다.
    바깥 분할(시드 42):  train → tr(90%) + va(10%)        … va가 '리더보드 정답' 역할
    안쪽 분할(시드 s):   tr → tr2(81%) + va2(9%)          … 랭커는 여기서만 학습 (va를 전혀 보지 않음)
    적용: tr 전체로 만든 feature(바깥 fold)에 랭커를 적용하고 va로 채점  → 학습 81% / 적용 90% (비율 0.9로 동일)
  비교하는 방법
    raw   그대로 적용 (지금까지의 방식)
    qmap  적용 쪽 feature를 분위 매핑으로 학습 쪽 분포에 맞춤 (최재성 21단계 방식)
    sf    스케일에 영향받는 원점수를 빼고 유저 안 순위·정규화 feature만 사용
    tta   적용 쪽도 학습과 같은 조건으로: 이력의 90%만 쓴 feature를 여러 벌 만들어 예측을 평균
          (안쪽 fold가 곧 '90%만 쓴 feature'. 그 fold로 학습하지 않은 랭커로 예측)

[final] 고른 방법으로 제출 파일 생성.

    python scripts/VX_FashionCLIP_ImageSimilarity/ranker.py nested
    python scripts/VX_FashionCLIP_ImageSimilarity/ranker.py final --method tta --feats raw
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))  # 최재성(gnoesj) 기반 코드 사본
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 이 폴더

import gpu  # noqa: E402
import lightgbm as lgb  # noqa: E402
from features import DATE_WINDOWS, RANK_COLS, RANK_COLS_NEW, add_rank_features, fold_path  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

DROP = {"user_id", "item_id", "y", "pred", "src"}
RANKED = RANK_COLS + RANK_COLS_NEW + [f"d_w{w}" for w in DATE_WINDOWS]  # 유저 안 순위(r_)·정규화(z_)를 만들 점수
# 이력의 합·개수로 계산돼서 이력 길이에 비례해 커지는 feature (sf에서는 제외; 순위·정규화 버전은 남음)
RAW_SUM = ["s_rp3", "s_ease", "s_rp3_rec", "s_knn", "s_sd", "s_ease1k", "s_p3", "s_trn", "s_trs", "s_gfcf", "s_bpr",
           "s_ials", "d_w1", "d_w7", "d_w30", "n_store", "n_leaf", "n_cat2", "n_dept", "u_n"]
LGB_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=31, min_child_samples=300,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12)
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="auc", eta=0.03, tree_method="hist", device="cuda",
                  grow_policy="lossguide", max_leaves=31, max_depth=0, min_child_weight=0.5, subsample=0.8,
                  colsample_bytree=0.9, reg_lambda=10, max_bin=256, verbosity=0)
KIND = "xgb"


def with_pos(F):
    return F[F.groupby("user_id")["y"].transform("max") > 0]


def halves(outer, inner, A):
    """큰 fold를 A/B 유저 절반씩 따로 저장해 두고(최초 1회), 이후에는 필요한 절반만 읽어 메모리를 아낀다."""
    base = fold_path(outer, inner)
    pa, pb = base.with_name(base.stem + "_A.pkl"), base.with_name(base.stem + "_B.pkl")
    if not (pa.exists() and pb.exists()):
        F = pd.read_pickle(base)
        m = np.isin(F["user_id"].to_numpy(), A)
        pd.to_pickle(F[m].reset_index(drop=True), pa)
        pd.to_pickle(F[~m].reset_index(drop=True), pb)
        del F
    return pa, pb


def load(path, only_pos=False):
    F = add_rank_features(pd.read_pickle(path), RANKED)  # 순위는 그 유저의 전체 후보 안에서 계산
    return with_pos(F) if only_pos else F


def feats_of(F, mode):
    cols = [c for c in F.columns if c not in DROP]
    return [c for c in cols if c not in RAW_SUM] if mode == "sf" else cols


def dmat(F, feats, ref=None):
    """랭커 학습용 행렬. 한 번 만들어 시드마다 재사용하고, 원본 표는 지워서 메모리를 아낀다."""
    if KIND == "xgb":
        import xgboost as xgb

        return xgb.QuantileDMatrix(F[feats], F["y"], ref=ref, max_bin=XGB_PARAMS["max_bin"])
    return lgb.Dataset(F[feats], F["y"], reference=ref, free_raw_data=False)


def fit(dtr, seed, dva=None, rounds=6000, early=150):
    """반환: (모델, 트리 수). dva가 있으면 early stopping, 없으면 rounds만큼."""
    if KIND == "xgb":
        import xgboost as xgb

        p = {**XGB_PARAMS, "seed": seed}
        if dva is None:
            return xgb.train(p, dtr, rounds), rounds
        m = xgb.train(p, dtr, rounds, evals=[(dva, "val")], early_stopping_rounds=early, verbose_eval=False)
        return m, m.best_iteration + 1
    p = {**LGB_PARAMS, "seed": seed}
    if dva is None:
        return lgb.train(p, dtr, num_boost_round=rounds), rounds
    m = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(early, verbose=False)])
    return m, m.best_iteration


def load_train_part(path):
    """학습용 절반(A 유저)에서 정답이 후보에 있는 유저만 남긴 표. 순위 계산이 오래 걸려서 결과를 저장해 둔다."""
    cache = path.with_name(path.stem + "pos.pkl")
    if cache.exists():
        return pd.read_pickle(cache)
    F = load(path, only_pos=True).reset_index(drop=True)
    pd.to_pickle(F, cache)
    return F


def predict(model, F, feats, n_trees, chunk=2_000_000):
    out = np.empty(len(F), np.float32)
    for s in range(0, len(F), chunk):
        X = F.iloc[s:s + chunk][feats]
        if isinstance(model, lgb.Booster):
            out[s:s + chunk] = model.predict(X, num_iteration=n_trees)
        else:
            import xgboost as xgb

            out[s:s + chunk] = model.predict(xgb.DMatrix(X), iteration_range=(0, n_trees))
    return out


def qmap(Ft, ref, cols, knots=1000, sample=1_500_000):
    """Ft의 각 feature를 ref 분포에 맞춤: Ft 안에서의 분위 → ref에서 같은 분위의 값. (순위·정규화 feature는 제외)"""
    rng, qs = np.random.default_rng(0), np.linspace(0, 1, knots + 1)
    for c in cols:  # 메모리를 아끼려고 Ft를 제자리에서 바꿈
        a, b = Ft[c].to_numpy(), ref[c].to_numpy()
        ka = np.nanquantile(a if len(a) <= sample else rng.choice(a, sample, replace=False), qs)
        kb = np.nanquantile(b if len(b) <= sample else rng.choice(b, sample, replace=False), qs)
        ku, idx = np.unique(ka, return_index=True)
        Ft[c] = np.interp(a, ku, kb[idx]).astype(np.float32) if len(ku) > 1 else a
    return Ft


def top_k(u, i, score, k=K):
    o = np.lexsort((-score, u))
    u, i = u[o], i[o]
    first = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    return {int(u[a]): i[a:a + k][u[a:a + k] == u[a]].tolist() for a in first}


def average_over_folds(parts):
    """여러 fold의 (user, item, pred)를 합쳐 (user, item)별 평균. 어떤 fold에서 후보가 아니었으면 0으로 침."""
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby(["user_id", "item_id"], sort=False)["pred"].sum().reset_index()
    g["pred"] /= len(parts)
    return g


def paired(name, h, h0, den):
    d = h - h0
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    boots = d[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    log(f"  >> {name}: {d.sum() / den.sum():+.5f} ({d.sum() / h0.sum() * 100:+.2f}%)  95% CI [{lo:+.5f}, {hi:+.5f}]  "
        f"P(차이≤0)={(boots <= 0).mean():.3f}")


# ───────────────────────── nested 검증 ─────────────────────────
def nested(args):
    train = load_train()
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)

    def score(u, i, pred):
        rec = top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)

    inner = args.inner
    paths = {s: halves(SEED, s, A) for s in [None] + inner}  # 큰 파일을 먼저 반으로 나눠 둠
    # early stopping용: 안쪽 fold 하나의 B 유저 일부 (안쪽 라벨만 씀, va는 전혀 쓰지 않음)
    v = load(paths[inner[0]][1], only_pos=True)
    vu = v["user_id"].unique()
    validI = v[np.isin(v["user_id"].to_numpy(), np.random.default_rng(1).choice(vu, len(vu) // 3, replace=False))]
    del v
    refI = pd.read_pickle(paths[inner[0]][1]).sample(1_500_000, random_state=0)  # qmap 기준 분포: 학습 조건(81%)의 후보
    # 1) 학습 행렬을 먼저 만들고 원본 표는 지움
    trainI = pd.concat([load_train_part(paths[s][0]) for s in inner], ignore_index=True)
    n_train = len(trainI)
    feats, dm = {}, {}
    for mode in ("raw", "sf"):
        feats[mode] = feats_of(trainI, mode)
        dtr = dmat(trainI, feats[mode])
        dm[mode] = (dtr, dmat(validI, feats[mode], ref=dtr))
    del trainI
    # 2) 적용 대상: tr 전체로 만든 feature, B 유저
    OB = load(paths[None][1])
    log(f"학습 {n_train:,}행 (안쪽 fold {len(inner)}개, A 유저) | 적용 {len(OB):,}행 (B 유저 {len(usB):,}명)")
    uB, iB = OB["user_id"].to_numpy(), OB["item_id"].to_numpy()
    res, raw_models = {}, []
    for mode in ("raw", "sf"):
        hs = []
        for seed in args.seeds:
            t = time.time()
            model, n = fit(dm[mode][0], seed, dm[mode][1])
            hs.append(score(uB, iB, predict(model, OB, feats[mode], n)))
            log(f"  [{mode}] seed {seed}: {hs[-1].sum() / den.sum():.5f}  (trees {n}, {time.time() - t:.0f}s)")
            if mode == "raw":
                raw_models.append((model, n))
        res[mode] = np.mean(hs, axis=0)
    del dm
    # qmap: 같은 raw 랭커를, 분위 매핑으로 학습 분포에 맞춘 feature에 적용 (순위·정규화 feature는 그대로)
    qmap(OB, refI, [c for c in feats["raw"] if not c.startswith(("r_", "z_"))])
    hs = [score(uB, iB, predict(m, OB, feats["raw"], n)) for m, n in raw_models]
    for seed, h in zip(args.seeds, hs):
        log(f"  [qmap] seed {seed}: {h.sum() / den.sum():.5f}")
    res["qmap"] = np.mean(hs, axis=0)
    del OB, refI, raw_models

    # 3) tta: 안쪽 fold s의 feature(이력 81%)를, s로 학습하지 않은 랭커로 예측 → fold 평균
    for mode in args.tta_feats:
        parts = {seed: [] for seed in args.seeds}
        for s in inner:
            t = time.time()
            tr_s = pd.concat([load_train_part(paths[x][0]) for x in inner if x != s], ignore_index=True)
            dtr = dmat(tr_s, feats[mode])
            del tr_s
            dva = dmat(validI, feats[mode], ref=dtr)
            FB = load(paths[s][1])
            FB = FB[FB["y"] == 0]  # va2 정답은 tr에 있는 아이템 → 이미 본 것이므로 추천 대상에서 제외
            for seed in args.seeds:
                model, n = fit(dtr, seed, dva)
                parts[seed].append(pd.DataFrame({"user_id": FB["user_id"].to_numpy(), "item_id": FB["item_id"].to_numpy(),
                                                 "pred": predict(model, FB, feats[mode], n)}))
            log(f"  [tta-{mode}] 안쪽 fold {s} 예측 완료 ({time.time() - t:.0f}s)")
            del FB, dtr, dva
        hs = []
        for seed in args.seeds:
            g = average_over_folds(parts[seed])
            hs.append(score(g["user_id"].to_numpy(), g["item_id"].to_numpy(), g["pred"].to_numpy()))
            log(f"  [tta-{mode}] seed {seed}: {hs[-1].sum() / den.sum():.5f}")
        res[f"tta-{mode}"] = np.mean(hs, axis=0)

    log("== 결과 (B 유저, 시드 평균). 기준 = raw (그대로 적용)")
    for k, h in res.items():
        log(f"  {k:8s} Recall@20 = {h.sum() / den.sum():.5f}")
    for k, h in res.items():
        if k != "raw":
            paired(f"{k} − raw", h, res["raw"], den)
    np.savez(OUTPUT_DIR / "kwonyeonghun_V2_nested.npz", usB=usB, den=den, **{k.replace("-", "_"): v for k, v in res.items()})


# ───────────────────────── 최종 학습·제출 ─────────────────────────
def dmat_stream(paths, feats):
    """여러 파일을 하나씩 읽어 학습 행렬을 만든다 (전체를 한 번에 메모리에 올리지 않음)."""
    if KIND != "xgb":
        return dmat(pd.concat([pd.read_pickle(q) for q in paths], ignore_index=True), feats)
    import xgboost as xgb

    class Stream(xgb.DataIter):
        def __init__(self):
            self.i = 0
            super().__init__()

        def next(self, input_data):
            if self.i == len(paths):
                return False
            F = pd.read_pickle(paths[self.i])
            input_data(data=F[feats], label=F["y"])
            self.i += 1
            return True

        def reset(self):
            self.i = 0

    return xgb.QuantileDMatrix(Stream(), max_bin=XGB_PARAMS["max_bin"])


def _share_new(g, old):
    """test top-20 중 '기존 출처(rp3·ease top150, 순서 top30)에 없는 후보' 비율."""
    o = np.lexsort((-g["pred"].to_numpy(), g["user_id"].to_numpy()))
    uo = g["user_id"].to_numpy()[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
    top = o[(np.arange(len(uo)) - start) < K]
    return float(np.mean((g["src"].to_numpy()[top] & old) == 0))


def _models(mdir, parts, feats, rounds, seeds):
    """저장된 모델이 있으면 불러오고, 없으면 학습 후 저장 (XGBoost)."""
    import xgboost as xgb

    paths = [mdir / f"seed{sd}.json" for sd in seeds]
    if all(q.exists() for q in paths):
        out = []
        for q in paths:
            m = xgb.Booster()
            m.load_model(q)
            out.append(m)
        log(f"  저장된 모델 {len(out)}개 불러옴: {mdir.name}")
        return out
    dtr = dmat_stream(parts, feats)
    out = [fit(dtr, sd, rounds=rounds)[0] for sd in seeds]
    del dtr
    mdir.mkdir(exist_ok=True)
    for m, q in zip(out, paths):
        m.save_model(q)
    log(f"  학습·저장: {mdir.name} ({len(parts)}개 파일, 시드 {list(seeds)})")
    return out


def final(args):
    """제출 파일 2개.
    Q   : 모든 fold로 학습한 랭커를 제출용 feature(전체 train, 이력 100%)에 적용. feature는 분위 매핑으로 학습 분포에 맞춤.
    mix : Q와 P의 평균. P는 서브샘플 예측: fold s의 feature(이력 90%, 학습과 같은 조건)에서 이미 본 아이템(y=1)을 빼고,
          fold s로 학습하지 않은 랭커(나머지 fold)로 예측한 뒤 fold들끼리 평균 (교차 적합: 같은 행을 학습에 쓴 랭커로
          예측하지 않음). 최재성 v5에서 Q 0.07831 → Q+P 평균 0.07876 (+0.6%)으로 확인된 방식."""
    from features import BIT

    old = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    folds = args.folds
    pos = {}
    for o in folds:
        pos[o] = []
        for half in halves(o, None, A):
            load_train_part(half)
            pos[o].append(half.with_name(half.stem + "pos.pkl"))
    feats = feats_of(pd.read_pickle(pos[folds[0]][0]).iloc[:5], args.feats)
    tag = f"VX_{args.feats}_r{args.rounds}"

    # Q: 전체 fold 랭커 + 분위 매핑
    models = _models(OUTPUT_DIR / f"{tag}_all", [q for o in folds for q in pos[o]], feats, args.rounds,
                     [42 + k for k in range(args.n_models)])
    ref = pd.read_pickle(halves(folds[0], None, A)[1]).sample(1_500_000, random_state=0)
    cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
    ref = ref[cols]
    out = []
    for half in halves(None, None, A):
        Ft = load(half)
        qmap(Ft, ref, cols)
        out.append(pd.DataFrame({"user_id": Ft["user_id"].to_numpy(), "item_id": Ft["item_id"].to_numpy(),
                                 "src": Ft["src"].to_numpy(),
                                 "pred": np.mean([predict(m, Ft, feats, args.rounds) for m in models], axis=0)}))
        del Ft
    Q = pd.concat(out, ignore_index=True)
    del out, ref, models
    log(f"Q (분위 매핑): test top-20 새 출처 {_share_new(Q, old) * 100:.2f}%")

    # P: 교차 적합 서브샘플
    Ps = []
    for o in folds:
        others = [q for x in folds if x != o for q in pos[x]]
        ms = _models(OUTPUT_DIR / f"{tag}_without{o}", others, feats, args.rounds, [42])
        part = []
        for half in halves(o, None, A):
            F = load(half)
            F = F[F["y"] == 0]  # 이 fold에서 숨긴 10%는 전체 train에서는 이미 본 아이템 → 후보에서 제외
            part.append(pd.DataFrame({"user_id": F["user_id"].to_numpy(), "item_id": F["item_id"].to_numpy(),
                                      "src": F["src"].to_numpy(),
                                      "pred": np.mean([predict(m, F, feats, args.rounds) for m in ms], axis=0)}))
            del F
        Po = pd.concat(part, ignore_index=True)
        log(f"P_{o} (서브샘플, fold {o} 제외 랭커): test top-20 새 출처 {_share_new(Po, old) * 100:.2f}%")
        Ps.append(Po[["user_id", "item_id", "pred"]])
        del part, Po, ms
    P = average_over_folds(Ps)
    del Ps

    # mix = (P + Q) / 2, 한쪽에만 있는 후보는 다른 쪽을 0으로 봄
    M = Q[["user_id", "item_id", "src", "pred"]].merge(P, on=["user_id", "item_id"], how="outer", suffixes=("_q", "_p"))
    M["src"] = M["src"].fillna(0).astype(np.int64)
    M["pred"] = (M["pred_q"].fillna(0) + M["pred_p"].fillna(0)) / 2
    log(f"mix (Q+P 평균): test top-20 새 출처 {_share_new(M, old) * 100:.2f}%  (검증 조건 약 22%)")
    seen = user_item_sets(train)
    for name, g in (("qmap", Q), ("mix", M)):
        nm = f"kwonyeonghun_VX_{name}_{args.feats}_f{len(folds)}"
        pd.to_pickle(g[["user_id", "item_id", "pred"]], OUTPUT_DIR / f"{nm}_pred.pkl")
        save_submission(top_k(g["user_id"].to_numpy(), g["item_id"].to_numpy(), g["pred"].to_numpy()), test_users, nm,
                        seen=seen)


def main():
    global KIND
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["nested", "final"])
    ap.add_argument("--booster", default="auto", choices=["auto", "xgb", "lgb"])
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--inner", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--tta-feats", nargs="*", default=["raw"])
    ap.add_argument("--feats", default="raw", choices=["raw", "sf"])
    ap.add_argument("--folds", type=int, nargs="+", default=[42, 1, 2])
    ap.add_argument("--rounds", type=int, default=900)
    ap.add_argument("--n-models", type=int, default=3)
    args = ap.parse_args()
    KIND = args.booster if args.booster != "auto" else ("xgb" if gpu.cuda_ok() else "lgb")
    LGB_PARAMS["learning_rate"] = XGB_PARAMS["eta"] = args.lr
    XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    log(f"랭커: {'XGBoost (' + XGB_PARAMS['device'] + ')' if KIND == 'xgb' else 'LightGBM (cpu)'}, lr {args.lr}")
    (nested if args.mode == "nested" else final)(args)


if __name__ == "__main__":
    main()
