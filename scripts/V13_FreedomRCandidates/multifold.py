"""[V9] 학습 fold 32개로 3종 랭커(XGBoost·CatBoost·신경망)를 학습·예측하는 공통 코드 — 담당: kwonyeonghun (권영훈)

[V9] V8의 fold 16개(분할 시드 42·1·2·3~15)에 새 fold 16개(분할 시드 24~39)를 더함. P용 서브샘플(16~23)은 학습에 쓰지 않음.
새 fold는 학습에 쓰는 표본 파일(오답 20%, A·B 유저 각각)만 남기고 원본·절반 파일은 지움 (build_folds.py, fold당 약 0.73GB).
학습 행이 V8의 2배라 메모리를 V8 수준으로 맞추려고 CatBoost·신경망은 오답을 한 번 더 절반만 씀 (확률 보정에 반영).

V3~V7은 랭커를 fold 3개(분할 시드 42·1·2)로만 학습했습니다. V4·V5에서 서브샘플용으로 만든 fold 13개(분할 시드 3~15)에도
정답 라벨이 있어서, 이것까지 학습에 쓰면 정답 행이 약 5배가 됩니다.
학습 곡선(XGBoost, fold 1 → 2 → 3개: 0.07537 → 0.07605 → 0.07724)이 아직 포화되지 않아, 데이터를 늘리는 것이 가장 큰 개선 여지입니다.

메모리·시간을 맞추려고 오답 행은 NEG_RATE 비율만 남깁니다 (정답 행은 모두). 오답을 r 비율로 줄여 학습한 모델의 확률 p'는
오즈가 1/r배 커져 있으므로, 예측 후 p = r·p' / (r·p' + 1 − p')로 되돌립니다 (로짓에 log r을 더하는 것과 같음).
그래서 출력이 V2~V7과 같은 척도의 확률이 되고, 분위 매핑 Q + 서브샘플 평균 P("후보가 아니면 0점")에 그대로 쓸 수 있습니다.
"""
import time
import zlib

import numpy as np
import pandas as pd

import nn_ranker as NN
import ranker as R
from gnoesj_features import log

NEW_FOLDS = list(range(24, 40))  # [V9] 새 학습 fold
TRAIN_FOLDS = [42, 1, 2] + list(range(3, 16)) + NEW_FOLDS
NEG_RATE = 0.2
W_CAT, W_MLP = 0.3, 0.2  # V6·V7과 같은 혼합 비중: (1 − W_MLP)·((1 − W_CAT)·XGBoost + W_CAT·CatBoost) + W_MLP·신경망


def sub_file(half, rate=NEG_RATE):
    """절반 파일 → 순위 feature 계산 → 정답이 후보에 있는 유저만 → 오답 행을 rate 비율로 표본 → 저장(캐시)."""
    out = half.with_name(half.stem + f"sub{round(rate * 100)}.pkl")
    if out.exists():
        return out
    t = time.time()
    pos = half.with_name(half.stem + "pos.pkl")
    F = pd.read_pickle(pos) if pos.exists() else R.load(half, only_pos=True)
    keep = (F["y"].to_numpy() == 1) | (np.random.default_rng(zlib.crc32(half.stem.encode())).random(len(F)) < rate)
    pd.to_pickle(F[keep].reset_index(drop=True), out)
    log(f"  표본 파일 {out.name}: {len(F):,} → {keep.sum():,}행 ({time.time() - t:.0f}s)")
    return out


def subs_of(o, A):
    """[V9] fold o의 A·B 유저 표본 파일. 이미 있으면 그대로 (새 fold는 원본·절반 파일이 지워져 있음)."""
    from features import fold_path

    base = fold_path(o)
    out = [base.with_name(base.stem + f"_{h}sub{round(NEG_RATE * 100)}.pkl") for h in "AB"]
    return out if all(q.exists() for q in out) else [sub_file(h) for h in R.halves(o, None, A)]


def calibrate(p, rate):
    p = np.asarray(p, np.float64)
    return (rate * p / (rate * p + 1 - p)).astype(np.float32)


def _rows(paths, feats, keep_neg=1.0, seed=0):
    """표본 파일들을 읽어 (X float32, y). keep_neg < 1이면 오답을 그 비율로 더 줄임 (CatBoost 메모리용)."""
    Xs, ys = [], []
    rng = np.random.default_rng(seed)
    for q in paths:
        F = pd.read_pickle(q)
        if keep_neg < 1:
            F = F[(F["y"].to_numpy() == 1) | (rng.random(len(F)) < keep_neg)]
        Xs.append(F[feats].to_numpy(np.float32))
        ys.append(F["y"].to_numpy(np.int8))
        del F
    return np.concatenate(Xs), np.concatenate(ys)


# ───────────────────────── 학습 ─────────────────────────
def train_xgb(mdir, paths, feats, seeds, dva_path=None, rounds=None):
    """dva_path가 있으면 조기 종료(로컬), 없으면 rounds 고정(제출용). 모델: mdir/xgb_s{seed}.json, 트리 수: .trees"""
    import xgboost as xgb  # noqa: F401

    todo = [s for s in seeds if not (mdir / f"xgb_s{s}.json").exists()]
    if not todo:
        return
    R.KIND = "xgb"
    t = time.time()
    dtr = R.dmat_stream(paths, feats)
    dva = R.dmat(pd.read_pickle(dva_path), feats, ref=dtr) if dva_path else None
    log(f"[xgb] 학습 행렬 준비 ({len(paths)}개 파일, {time.time() - t:.0f}s)")
    for s in todo:
        t = time.time()
        m, nt = R.fit(dtr, s, dva) if dva is not None else R.fit(dtr, s, rounds=rounds)
        m.save_model(mdir / f"xgb_s{s}.json")
        (mdir / f"xgb_s{s}.trees").write_text(str(int(nt)))
        log(f"[xgb] seed {s}: 트리 {nt}개 ({time.time() - t:.0f}s)")
    del dtr, dva


def train_cat(mdir, paths, feats, seeds, keep_neg=1.0, dva_path=None, iters=None):
    from catboost import CatBoostClassifier, Pool

    todo = [s for s in seeds if not (mdir / f"cat_s{s}.cbm").exists()]
    if not todo:
        return
    t = time.time()
    X, y = _rows(paths, feats, keep_neg, seed=7)
    n = len(X)
    dtr = Pool(X, y)
    del X
    dva = None
    if dva_path:
        X, y = _rows([dva_path], feats)
        dva = Pool(X, y)
        del X
    log(f"[cat] 학습 행렬 {n:,}행 ({time.time() - t:.0f}s)")
    for s in todo:
        t = time.time()
        if dva is not None:
            m = CatBoostClassifier(**R.CAT_PARAMS, random_seed=s)
            m.fit(dtr, eval_set=dva)
        else:
            p = {k: v for k, v in R.CAT_PARAMS.items() if k not in ("od_type", "od_wait", "use_best_model")}
            m = CatBoostClassifier(**{**p, "iterations": iters}, random_seed=s)
            m.fit(dtr)
        m.save_model(str(mdir / f"cat_s{s}.cbm"))
        (mdir / f"cat_s{s}.trees").write_text(str(m.tree_count_))
        log(f"[cat] seed {s}: 트리 {m.tree_count_}개 ({time.time() - t:.0f}s)")
    del dtr, dva


def train_mlp(mdir, paths, feats, seeds, dva_path=None, epochs=None, keep_neg=1.0):
    prep_path = mdir / "mlp_prep.pkl"
    if not prep_path.exists():
        smp = pd.concat([(lambda F: F.sample(min(100_000, len(F)), random_state=0))(pd.read_pickle(q)[feats])
                         for q in paths])  # [V13] 작은 파일(스모크 테스트)에서도 동작하게 min 추가 — 전체 실행 결과는 같음
        pd.to_pickle(NN.Prep().fit(smp.to_numpy(np.float32)), prep_path)
        del smp
    prep = pd.read_pickle(prep_path)
    todo = [s for s in seeds if not (mdir / f"mlp_s{s}.pt").exists()]
    if not todo:
        return
    t = time.time()
    Xs, ys = [], []
    rng = np.random.default_rng(11)
    for q in paths:
        F = pd.read_pickle(q)
        if keep_neg < 1:  # [V9] 메모리: 오답을 keep_neg 비율만 (확률 보정은 NEG_RATE·keep_neg로)
            F = F[(F["y"].to_numpy() == 1) | (rng.random(len(F)) < keep_neg)]
        Xs.append(prep.transform(F[feats].to_numpy(np.float32)))
        ys.append(F["y"].to_numpy(np.int8))
        del F
    # [V13, 권영훈 PC] np.concatenate는 조각들과 합친 배열을 동시에 들고 있어 RAM이 2배 → 미리 잡은 배열에 옮기며 조각을 바로 버림 (결과 같음)
    X = np.empty((sum(len(a) for a in Xs), Xs[0].shape[1]), Xs[0].dtype)
    a0 = 0
    for k in range(len(Xs)):
        X[a0:a0 + len(Xs[k])] = Xs[k]
        a0 += len(Xs[k])
        Xs[k] = None
    y = np.concatenate(ys)
    del Xs, ys
    Xv = yv = None
    if dva_path:
        V = pd.read_pickle(dva_path)
        Xv, yv = prep.transform(V[feats].to_numpy(np.float32)), V["y"].to_numpy(np.int8)
        del V
    log(f"[mlp] 학습 행렬 {len(X):,}행 x {X.shape[1]}열 ({time.time() - t:.0f}s)")
    for s in todo:
        t = time.time()
        m, ep = NN.fit(X, y, Xv, yv, seed=s, log=log) if Xv is not None else NN.fit(X, y, seed=s, epochs=epochs, log=log)
        NN.save(m, mdir / f"mlp_s{s}.pt")
        (mdir / f"mlp_s{s}.epochs").write_text(str(ep))
        log(f"[mlp] seed {s}: 에폭 {ep} ({time.time() - t:.0f}s)")
    del X, y, Xv, yv


# ───────────────────────── 예측 ─────────────────────────
class Models:
    """저장된 3종 모델을 불러와 한 프레임에 대해 종류별 (보정된) 확률을 낸다."""

    def __init__(self, mdir, xgb_seeds, cat_seeds, mlp_seeds, rate_xgb, rate_cat, rate_mlp):
        import xgboost as xgb
        from catboost import CatBoostClassifier

        self.xgb = []
        for s in xgb_seeds:
            m = xgb.Booster()
            m.load_model(mdir / f"xgb_s{s}.json")
            self.xgb.append((m, int((mdir / f"xgb_s{s}.trees").read_text())))
        self.cat = []
        for s in cat_seeds:
            m = CatBoostClassifier()
            m.load_model(str(mdir / f"cat_s{s}.cbm"))
            self.cat.append(m)
        self.prep = pd.read_pickle(mdir / "mlp_prep.pkl")
        self.mlp = [NN.load(mdir / f"mlp_s{s}.pt", self.prep.dim) for s in mlp_seeds]
        self.rate = {"xgb": rate_xgb, "cat": rate_cat, "mlp": rate_mlp}

    def predict(self, F, feats, chunk=2_000_000):
        import xgboost as xgb

        out = {k: np.zeros(len(F), np.float64) for k in ("xgb", "cat", "mlp")}
        for a in range(0, len(F), chunk):
            X = F.iloc[a:a + chunk][feats].to_numpy(np.float32)
            d = xgb.DMatrix(X, feature_names=list(feats))  # 학습 때와 같은 feature 이름
            for m, nt in self.xgb:
                out["xgb"][a:a + chunk] += calibrate(m.predict(d, iteration_range=(0, nt)), self.rate["xgb"])
            for m in self.cat:
                out["cat"][a:a + chunk] += calibrate(m.predict(X, prediction_type="Probability", thread_count=12)[:, 1],
                                                     self.rate["cat"])
            Xt = self.prep.transform(X)
            for m in self.mlp:
                out["mlp"][a:a + chunk] += calibrate(NN.predict([m], Xt), self.rate["mlp"])
            del X, d, Xt
        out["xgb"] /= len(self.xgb)
        out["cat"] /= len(self.cat)
        out["mlp"] /= len(self.mlp)
        return {k: v.astype(np.float32) for k, v in out.items()}


def blend(p, w_cat=W_CAT, w_mlp=W_MLP):
    return ((1 - w_mlp) * ((1 - w_cat) * p["xgb"] + w_cat * p["cat"]) + w_mlp * p["mlp"]).astype(np.float32)


# ───────────────────────── 제출 ─────────────────────────
def _local_counts(dloc, name, seeds, ext):
    return [int((dloc / f"{name}_s{s}.{ext}").read_text()) for s in seeds]


def final(args):
    """[V9] 제출 파일: (1 − w)·Q + w·P  (V8과 같고 학습 fold만 32개)
    랭커 = 학습 fold 16개의 A·B 유저 모두로 학습 (오답 20% 표본, CatBoost는 메모리 때문에 10%). 반복 수는 로컬 조기 종료 결과로 정함:
        XGBoost 시드 3개·CatBoost 시드 2개 = 로컬 트리 수 평균 × 1.2 (학습 행이 로컬의 2배), 신경망 시드 5개 = 로컬 에폭 중앙값
    Q = 제출용 feature(이력 100%)를 분위 매핑으로 학습 분포에 맞춘 뒤 3종 예측 → 혼합          ← V2~V7과 같은 보정
    P = 새 서브샘플(분할 시드 --p-subsamples, 학습에 쓰지 않은 분할) 3종 예측 → 혼합 → 평균 (후보가 아니면 0점)
    혼합 = (1 − 신경망 비중)·((1 − CatBoost 비중)·XGBoost + CatBoost 비중·CatBoost) + 신경망 비중·신경망  ← V7과 같은 비중"""
    from features import BIT

    from src.config import OUTPUT_DIR
    from src.data import load_test_users, load_train, user_item_sets
    from src.submission import save_submission

    old_bit = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]
    train = load_train()
    test_users = load_test_users()
    A = np.random.default_rng(0).choice(np.sort(test_users), len(test_users) // 2, replace=False)
    mdir, dloc = OUTPUT_DIR / "V9_models", OUTPUT_DIR / "V9_local"
    mdir.mkdir(exist_ok=True)
    paths = [q for o in TRAIN_FOLDS for q in subs_of(o, A)]
    feats = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    xr = round(np.mean(_local_counts(dloc, "xgb", (42, 43), "trees")) * 1.2)
    cr = round(np.mean(_local_counts(dloc, "cat", (42, 43), "trees")) * 1.2)
    me = int(np.median(_local_counts(dloc, "mlp", (42, 43, 44, 45, 46), "epochs")))
    log(f"학습 파일 {len(paths)}개 (fold {len(TRAIN_FOLDS)}개 x A·B 유저). 반복 수: XGBoost {xr}, CatBoost {cr}, 신경망 에폭 {me}")
    train_xgb(mdir, paths, feats, args.xgb_seeds, rounds=xr)
    train_cat(mdir, paths, feats, args.cat_seeds, keep_neg=0.25, iters=cr)  # [V9] V8 0.5 → 0.25 (학습 행이 2배)
    train_mlp(mdir, paths, feats, args.mlp_seeds, epochs=me, keep_neg=0.5)  # [V9] V8 1.0 → 0.5
    M = Models(mdir, args.xgb_seeds, args.cat_seeds, args.mlp_seeds, NEG_RATE, NEG_RATE * 0.25, NEG_RATE * 0.5)

    def frame(F):
        p = M.predict(F, feats)
        return pd.DataFrame({**p, "old": ((F["src"].to_numpy() & old_bit) != 0).astype(np.int8)}, index=R._key(F))

    def share(X, col="pred"):
        return R._share_old(X.index.to_numpy() // 100000, X[col].to_numpy(), X["old"].to_numpy()) * 100

    # Q (분위 매핑)
    qpath = OUTPUT_DIR / f"kwonyeonghun_V9_Q_{args.feats}.pkl"
    if qpath.exists():
        Q = pd.read_pickle(qpath)
    else:
        t = time.time()
        ref = pd.read_pickle(R.halves(TRAIN_FOLDS[0], None, A)[1]).sample(1_500_000, random_state=0)
        cols = [c for c in feats if c in ref.columns and not c.startswith(("r_", "z_"))]
        ref = ref[cols]
        parts = []
        for half in R.halves(None, None, A):
            F = R.load(half)
            R.qmap(F, ref, cols)
            parts.append(frame(F))
            del F
        Q = pd.concat(parts)
        pd.to_pickle(Q, qpath)
        log(f"Q 예측 {len(Q):,}행 ({time.time() - t:.0f}s)")
    log("Q (분위 매핑) test top-20 새 출처: " + ", ".join(f"{k} {share(Q, k):.2f}%" for k in ("xgb", "cat", "mlp")))

    # P (새 서브샘플)
    Ps = []
    for s in args.p_subsamples:
        ppath = OUTPUT_DIR / f"kwonyeonghun_V9_P{s}_{args.feats}.pkl"
        t = time.time()
        if ppath.exists():
            X = pd.read_pickle(ppath)
        else:
            parts = []
            for half in R.halves(s, None, A):
                F = R.load(half)
                F = F[F["y"] == 0]  # 그 분할에서 뺀 10%는 전체 train에서는 이미 본 아이템
                parts.append(frame(F))
                del F
            X = pd.concat(parts)
            pd.to_pickle(X, ppath)
        log(f"P_{s}: test top-20 새 출처 " + ", ".join(f"{k} {share(X, k):.2f}%" for k in ("xgb", "cat", "mlp"))
            + f"  ({time.time() - t:.0f}s)")
        Ps.append(X)

    # 혼합 → 제출
    seen = user_item_sets(train)
    for c_ in args.cat_weights:
        for m_ in args.mlp_weights:
            def b(X):
                return pd.DataFrame({"pred": blend(X, c_, m_).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

            Qb, Pb = b(Q), R._avg_subsamples([b(X) for X in Ps], len(Ps))
            log(f"CatBoost {c_:g}, 신경망 {m_:g}: Q 새 출처 {share(Qb):.2f}%, P(서브샘플 {len(Ps)}개 평균) 새 출처 {share(Pb):.2f}%")
            for w in args.p_weights:
                mix = R._blend(Qb, Pb, w)
                u, i = mix.index.to_numpy() // 100000, mix.index.to_numpy() % 100000
                nm = f"kwonyeonghun_V9_f32_cat{c_:g}_mlp{m_:g}_w{w:g}_{args.feats}"
                log(f"mix w={w:g} (P 비중): test top-20 새 출처 {share(mix):.2f}% → {nm}")
                save_submission(R.top_k(u, i, mix["pred"].to_numpy()), test_users, nm, seen=seen)
