"""순서 정보 진단 3·4단계 (최상윤) — FREEDOM × 순서 교차, 후보 안 구분력 검사. 랭커 재학습 없음.

교수님 공지 범위(순서 정보를 특징으로 활용) 안의 실험, 일반 방법론 개선과 따로 기록.
평가: B1 × fold 42·1·2, 기존 후보(유저당 약 647개). V9 로컬 점수 = 0.6·xgbF16 + 0.4·mlp16 (실험 15 저장 예측, 확률 보정).
이웃 정보는 각 fold 관측 이력(tr)만 사용, 정답은 평가에만 사용.

3) 교차 분석: 기존 후보에서 FREEDOM 순위(fr_rank) 구간 × 이웃 수(ord_cnt30) 구간별 정답 밀도,
   FREEDOM 새 후보 행(FRc, 기존 후보 밖 상위 50)의 이웃 수별 정답 밀도, fr_s와 ord_w30 순위 상관.
4) 후보 안 구분력: 얕은 XGBoost 재정렬기(깊이 4, 300 rounds)를 B1 절반끼리 교차 학습해 Recall@20 짝 비교.
   기준 재정렬기 입력 = V9 로짓 + 기존 순서 feature 5개 + fr_rpct (기존 정보 그대로).
   추가 후보 (기존 정보와 다른 것만):
     coh  : 유저 단위 '이웃 일관성' — ±1·3·10 이웃 중 이 유저와 관측 상품을 1개 이상 공유한 비율, 평균 공유 수
            (이 유저에서 순서 신호를 얼마나 믿을 수 있는지. 최재성 C3는 상품 단위 cosine 가중이라 다름)
     rord : ord_w30·ord_cnt3의 유저 안 순위·최댓값 정규화 (기존 r_·z_ 대상에 순서 점수가 없음)
   V9 로짓을 출발점(base_margin)으로 고정하고 재정렬기는 보정분만 학습 (처음 판은 V9 로짓을 feature로만 넣어
   기준 재정렬기 0.08162 < V9 그대로 → 감도가 낮아 이 방식으로 바꿈). 1차 거름용이며 채택은 랭커 재학습으로 판단.

    python .../sean237333_ordprobe2.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
from gnoesj_features import load_block_rank, log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_frcand import BIT_FR50, out_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (42, 1, 2)
ORD = ["ord_cnt1", "ord_cnt3", "ord_cnt10", "ord_cnt30", "ord_w30"]
COH_W = (1, 3, 10)
BASE = ["v9_logit"] + ORD + ["fr_rpct"]
SETS = {"base": BASE,
        "+coh": BASE + [f"coh_share{w}" for w in COH_W] + [f"coh_ov{w}" for w in COH_W],
        "+rord": BASE + ["r_ord_w30", "z_ord_w30", "r_ord_cnt3", "z_ord_cnt3"]}
SETS["+coh+rord"] = sorted(set(SETS["+coh"]) | set(SETS["+rord"]), key=(SETS["+coh"] + SETS["+rord"]).index)
STACK = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", max_depth=4, eta=0.05,
             subsample=0.8, colsample_bytree=0.9, min_child_weight=1, max_bin=256)
ROUNDS = 150
CACHE = OUTPUT_DIR / "sean237333_ordprobe2_B1rows.pkl"   # 재생성 가능한 중간 파일 (작업 끝나면 삭제)


def coherence(tr, users, rank):
    """유저마다 ±w 이웃과 관측 상품 공유: (공유 이웃 비율, 평균 공유 수)."""
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"], tr["item_id"])), shape=(N_USERS, N_ITEMS))
    X.data[:] = 1
    pos2user = np.argsort(rank)
    pos = rank[users]
    Xu = X[users]
    ov = {}
    for d in range(1, max(COH_W) + 1):
        for sgn in (-1, 1):
            q = np.clip(pos + sgn * d, 0, N_USERS - 1)
            valid = (pos + sgn * d >= 0) & (pos + sgn * d < N_USERS)
            o = np.asarray(Xu.multiply(X[pos2user[q]]).sum(1)).ravel() * valid
            ov[sgn * d] = (o, valid)
    out = {}
    for w in COH_W:
        ds = [s * d for d in range(1, w + 1) for s in (-1, 1)]
        nv = sum(ov[d][1] for d in ds).clip(min=1)
        out[f"coh_share{w}"] = (sum((ov[d][0] > 0) for d in ds) / nv).astype(np.float32)
        out[f"coh_ov{w}"] = (sum(ov[d][0] for d in ds) / nv).astype(np.float32)
    return pd.DataFrame(out, index=users)


def density_table(df, rows, cols, rlab, clab):
    g = df.groupby([rows, cols], observed=True)["y"].agg(["sum", "count"])
    T = (g["sum"] / g["count"] * 1000).unstack()
    N = g["count"].unstack()
    T.index.name, T.columns.name = rlab, clab
    return T, N


def main() -> None:
    t0 = time.time()
    dev = "cuda" if gpu.cuda_ok() else "cpu"
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    rank = load_block_rank()
    half = np.random.default_rng(11).random(len(B1)) < 0.5
    first_half = set(B1[half].tolist())
    parts, gts, fr_parts, spear = [], {}, [], []
    for o in FOLDS:
        tr, va = split_per_user(train, seed=o)
        gt = gt_from_df(va)
        gts[o] = {x: gt.get(x, set()) for x in B1}
    if CACHE.exists():
        D, FRN, spear = pd.read_pickle(CACHE)
        log(f"  캐시 사용: {CACHE.name}")
    for o in (() if CACHE.exists() else FOLDS):
        t = time.time()
        tr, va = split_per_user(train, seed=o)
        gt = gt_from_df(va)
        gts[o] = {x: gt.get(x, set()) for x in B1}
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        FB = E14.add_feats(FB, E14.fold_embed(o, train, None, None))
        px = np.load(X15.MDIR / f"predB1_o{o}_xgbF16.npy")
        pm = np.load(X15.MDIR / f"predB1_o{o}_mlp16.npy")
        assert len(px) == len(FB) == len(pm), "V9 로컬 예측과 후보 행 수 불일치"
        v = np.clip(0.6 * px + 0.4 * pm, 1e-7, 1 - 1e-7)
        D = FB[["user_id", "item_id"] + ORD + ["fr_rpct", "fr_rank", "fr_s"]].copy()
        del FB
        D["v9"] = v.astype(np.float32)
        D["v9_logit"] = np.log(v / (1 - v)).astype(np.float32)
        D["y"] = np.array([it in gts[o][uu] for uu, it in zip(D["user_id"].to_numpy(), D["item_id"].to_numpy())], np.int8)
        g = D.groupby("user_id", sort=False)
        for k in ("ord_w30", "ord_cnt3"):
            D[f"r_{k}"] = g[k].rank(ascending=False, method="average").astype(np.float32)
            D[f"z_{k}"] = (D[k] / (g[k].transform("max") + 1e-9)).astype(np.float32)
        C = coherence(tr, B1, rank)
        D = D.join(C, on="user_id")
        D["fold"] = o
        D["h1"] = D["user_id"].isin(first_half).to_numpy()
        spear.append(D[["fr_s", "ord_w30"]].rank().corr().iloc[0, 1])
        parts.append(D)
        N = pd.read_pickle(out_path(o))
        N = N[np.isin(N["user_id"].to_numpy(), B1) & ((N["src"].to_numpy().astype(np.int64) & BIT_FR50) != 0)]
        fr_parts.append(pd.DataFrame({"ord_cnt30": N["ord_cnt30"].to_numpy(), "ord_cnt3": N["ord_cnt3"].to_numpy(),
                                      "y": np.array([it in gts[o][uu] for uu, it in zip(N["user_id"].to_numpy(), N["item_id"].to_numpy())], np.int8)}))
        del N, tr, va
        log(f"  fold {o} 준비: 후보 {len(D):,}행, 정답 {int(D['y'].sum()):,} ({time.time() - t:.0f}s)")
    if not CACHE.exists():
        D = pd.concat(parts, ignore_index=True)
        del parts
        FRN = pd.concat(fr_parts, ignore_index=True)
        pd.to_pickle((D, FRN, spear), CACHE)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # ── 3) FREEDOM × 순서 교차 ──
    log(f"== 3) fr_s와 ord_w30의 후보 안 순위 상관 (Spearman, fold별): {', '.join(f'{x:.3f}' for x in spear)}")
    D["fr_bin"] = pd.cut(D["fr_rank"], [0, 20, 50, 100, 300, 10**6], labels=["1-20", "21-50", "51-100", "101-300", "301+"])
    D["ord_bin"] = pd.cut(D["ord_cnt30"], [-1, 0, 1, 3, 10**6], labels=["0", "1", "2-3", "4+"])
    T, Nn = density_table(D, "fr_bin", "ord_bin", "FREEDOM 순위", "이웃 수(±30)")
    log("== 3a) 기존 후보: FREEDOM 순위 × 이웃 수(±30) 정답 밀도 ‰\n" + T.round(2).to_string()
        + "\n   (행 수)\n" + Nn.to_string())
    FRN["ord_bin"] = pd.cut(FRN["ord_cnt30"], [-1, 0, 1, 3, 10**6], labels=["0", "1", "2-3", "4+"])
    g = FRN.groupby("ord_bin", observed=True)["y"].agg(["sum", "count"])
    g["밀도‰"] = g["sum"] / g["count"] * 1000
    log("== 3b) FREEDOM 새 후보(기존 후보 밖 상위 50): 이웃 수(±30)별 정답 밀도 (기존 후보 평균 0.733‰)\n" + g.round(3).to_string())
    D["coh_bin"] = pd.qcut(D["coh_share3"].rank(method="first"), 4, labels=["하위 25%", "25-50%", "50-75%", "상위 25%"])
    T2, _ = density_table(D, "coh_bin", "ord_bin", "이웃 일관성(±3)", "이웃 수(±30)")
    log("== 3c) 이웃 일관성(±3 공유 비율 사분위) × 이웃 수(±30) 정답 밀도 ‰\n" + T2.round(2).to_string())

    # ── 4) 후보 안 구분력: 교차 학습 재정렬기 ──
    u, i, f = D["user_id"].to_numpy(), D["item_id"].to_numpy(), D["fold"].to_numpy()
    H = {}

    def fold_hits(pred):
        h = np.zeros(len(B1))
        for o in FOLDS:
            m = f == o
            h += hits(u[m], i[m], pred[m], gts[o], B1)
        return h

    den = sum(np.array([min(len(gts[o][x]), K) for x in B1], np.float64) for o in FOLDS)
    H["V9 그대로"] = fold_hits(D["v9"].to_numpy())
    h1 = D["h1"].to_numpy()
    y = D["y"].to_numpy(np.float32)
    for nm, cols in SETS.items():
        t = time.time()
        Xall = D[cols].to_numpy(np.float32)
        pred = np.zeros(len(D), np.float32)
        imp = None
        margin = D["v9_logit"].to_numpy(np.float32)
        for trm in (h1, ~h1):
            dtr = xgb.DMatrix(Xall[trm], label=y[trm], base_margin=margin[trm], feature_names=cols)
            m = xgb.train({**STACK, "device": dev, "seed": 0}, dtr, ROUNDS)
            pred[~trm] = m.predict(xgb.DMatrix(Xall[~trm], base_margin=margin[~trm], feature_names=cols), output_margin=True)
            g_ = m.get_score(importance_type="gain")
            imp = g_ if imp is None else {k: imp.get(k, 0) + g_.get(k, 0) for k in set(imp) | set(g_)}
        H[nm] = fold_hits(pred)
        top = sorted(imp.items(), key=lambda kv: -kv[1])[:6]
        log(f"  재정렬기 {nm:10s}: Recall@20 {H[nm].sum() / den.sum():.5f}  중요도 상위 "
            + ", ".join(f"{k} {v / sum(imp.values()):.2f}" for k, v in top) + f" ({time.time() - t:.0f}s)")
    log(f"== 4) 후보 안 구분력 (B1 × 3 fold Recall@20): V9 그대로 {H['V9 그대로'].sum() / den.sum():.5f}")
    for nm in ("+coh", "+rord", "+coh+rord"):
        paired(f"재정렬기 {nm} − 재정렬기 base", H[nm], H["base"], den)
    paired("재정렬기 base − V9 그대로 (재정렬 자체 효과)", H["base"], H["V9 그대로"], den)
    np.savez(OUTPUT_DIR / "sean237333_hits3f_ordprobe2.npz", B1=B1, den=den,
             **{k.replace(" ", "_").replace("+", "p"): v for k, v in H.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
