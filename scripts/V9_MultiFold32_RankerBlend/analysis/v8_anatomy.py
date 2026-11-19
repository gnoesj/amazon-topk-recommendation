"""V8 해부: 최고점 모델(V8)이 어디서 정답을 놓치는지, 데이터의 어떤 부분이 아직 안 쓰였는지 — 담당: kwonyeonghun (권영훈)

fold 42 B 유저 (V8 로컬과 같은 후보·같은 예측 pred8.npz, V8 혼합 비중).
  1) 전체: 정답이 후보 안 몇 위에 있는가
  2) 유저 이력 길이별 / 3) 상품 인기도별 성적
  4) 경계 분석: 21~60위로 밀린 정답 vs 그 자리를 차지한 1~20위 오답 — 같은 유저 안에서 짝지어,
     어떤 feature가 정답 쪽을 더 높게 보는지 (짝 AUC). 랭커가 틀린 짝이므로 0.5보다 크면 '덜 쓰인 신호'
  5) 아직 안 쓴 데이터 항목(리뷰 helpful_vote·verified_purchase·리뷰 길이, 메타 Manufacturer·모델 번호·설명·단종 여부 등)으로
     같은 짝 AUC → 새 정보가 경계를 가를 수 있는가
  6) 2단계 재정렬: 상위 50개만, 같은 feature + V8 점수로 다시 학습 (B 유저 절반씩 교차) → 순위가 오르는가
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402

from src.config import K, N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_item_meta, load_reviews, load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

LEAK = ["i_rating_number", "i_avg_rating"]


def pair_auc(a, b):
    a, b = np.nan_to_num(a, nan=-1e9), np.nan_to_num(b, nan=-1e9)
    return float(np.mean(a > b) + 0.5 * np.mean(a == b))


def main():
    t0 = time.time()
    train = load_train()
    tr, va = split_per_user(train, seed=42)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den_u = pd.Series({x: min(len(gt[x]), K) for x in usB})
    n_gt_u = pd.Series({x: len(gt[x]) for x in usB})

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    s = MF.blend(dict(np.load(OUTPUT_DIR / "V8_local" / "pred8.npz"))).astype(np.float64)
    key = u.astype(np.int64) * 100000 + i
    y = np.isin(key, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    o = np.lexsort((-s, u))
    first = np.r_[0, np.flatnonzero(u[o][1:] != u[o][:-1]) + 1]
    rank = np.empty(len(o), np.int64)
    rank[o] = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    hit = y & (rank < K)
    den = den_u.sum()

    # 1) 전체
    log(f"== 1) 전체 (B 유저 {len(usB):,}명, 정답 {n_gt_u.sum():,}, 분모 {den:,})")
    log(f"  Recall@20 {hit.sum() / den:.5f} | 후보 안 정답 {y.sum():,} ({y.sum() / n_gt_u.sum():.1%}) | 적중 {hit.sum():,}")
    for lo, hi in ((0, 20), (20, 30), (30, 50), (50, 100), (100, 200), (200, 10**9)):
        m = y & (rank >= lo) & (rank < hi)
        log(f"  후보 안 정답의 순위 {lo + 1:>3}~{hi if hi < 10**8 else '':>4}: {m.sum():6,} ({m.sum() / y.sum():5.1%})")

    # 2) 유저 이력 길이별
    ntr = tr.groupby("user_id").size()
    log("== 2) 유저 이력 길이(로컬 train)별")
    hu = pd.Series(hit).groupby(u).sum().reindex(usB, fill_value=0)
    yu = pd.Series(y).groupby(u).sum().reindex(usB, fill_value=0)
    nb = ntr.reindex(usB).to_numpy()
    for lo, hi in ((0, 12), (12, 16), (16, 26), (26, 51), (51, 10**9)):
        m = (nb >= lo) & (nb < hi)
        log(f"  이력 {lo:>3}~{hi - 1 if hi < 10**8 else '':>4}: 유저 {m.sum():6,} | 정답 {n_gt_u[m].sum():6,} ({n_gt_u[m].sum() / n_gt_u.sum():5.1%}) | "
            f"후보 상한 {yu[m].sum() / n_gt_u[m].sum():5.1%} | Recall@20 {hu[m].sum() / den_u[m].sum():.4f}")

    # 3) 상품 인기도별
    c = np.bincount(tr["item_id"], minlength=N_ITEMS)
    gB = va[va["user_id"].isin(usB)]
    cg = c[gB["item_id"].to_numpy()]
    top = rank < K
    log("== 3) 상품 인기도(로컬 train 구매 수)별")
    for lo, hi in ((0, 11), (11, 21), (21, 51), (51, 101), (101, 301), (301, 10**9)):
        mg = (cg >= lo) & (cg < hi)
        mc = (c[i] >= lo) & (c[i] < hi)
        log(f"  구매 {lo:>3}~{hi - 1 if hi < 10**8 else '':>4}: 정답 {mg.sum():6,} ({mg.mean():5.1%}) | 후보 안 {(y & mc).sum() / max(mg.sum(), 1):5.1%} | "
            f"적중 {(hit & mc).sum() / max(mg.sum(), 1):5.1%} | top-20 자리 {(top & mc).sum() / top.sum():5.1%}, 그 정밀도 {(hit & mc).sum() / max((top & mc).sum(), 1):.2%}")

    # 4) 경계 분석 (기존 feature)
    F = R.load(R.halves(42, None, A)[1])
    assert np.array_equal(F["user_id"].to_numpy(), u) and np.array_equal(F["item_id"].to_numpy(), i)
    feats = R.feats_of(F.iloc[:5], "raw")
    pos = np.flatnonzero(y & (rank >= K) & (rank < 60))
    neg = np.flatnonzero(~y & (rank < K))
    pairs = pd.DataFrame({"u": u[pos], "p": pos}).merge(pd.DataFrame({"u": u[neg], "n": neg}), on="u")
    pp, nn = pairs["p"].to_numpy(), pairs["n"].to_numpy()
    log(f"== 4) 경계: 21~60위 정답 {len(pos):,}개 vs 같은 유저 1~20위 오답, 짝 {len(pairs):,}개 (유저 {pairs['u'].nunique():,})")
    aucs = {f: pair_auc(F[f].to_numpy()[pp], F[f].to_numpy()[nn]) for f in feats}
    srt = sorted(aucs.items(), key=lambda kv: -abs(kv[1] - 0.5))
    log("  정답 쪽이 높은 feature (AUC>0.5 = 랭커가 덜 쓴 신호): " + ", ".join(f"{k} {v:.3f}" for k, v in srt if v > 0.5)[:900])
    log("  오답 쪽이 높은 feature (랭커가 과하게 믿은 신호): " + ", ".join(f"{k} {v:.3f}" for k, v in srt if v < 0.5)[:900])

    # 5) 안 쓴 데이터 항목
    meta = load_item_meta(["store", "details", "description", "title"])
    det = meta["details"].map(lambda d: d if isinstance(d, dict) else {})
    manu = pd.factorize(det.map(lambda d: str(d.get("Manufacturer", "")).strip().lower()))[0]
    manu[det.map(lambda d: not d.get("Manufacturer")).to_numpy()] = -1
    store = load_meta_arrays()["store"]
    model_no = det.map(lambda d: str(d.get("Item model number", "")).strip().lower())
    sib = pd.factorize(pd.Series(store).astype(str) + "|" + model_no)[0]
    sib[(model_no == "").to_numpy()] = -1
    disc = det.map(lambda d: str(d.get("Is Discontinued By Manufacturer", "")).lower() == "yes").to_numpy().astype(float)
    desc_len = meta["description"].map(lambda x: len(" ".join(x)) if isinstance(x, list) else 0).to_numpy().astype(float)
    rv = load_reviews(["user_id", "item_id", "helpful_vote", "verified_purchase", "text"])
    rv = rv.merge(tr[["user_id", "item_id"]], on=["user_id", "item_id"])  # 로컬 train에 있는 리뷰만 (va 리뷰는 안 씀)
    rv["hv"] = pd.to_numeric(rv["helpful_vote"], errors="coerce").fillna(0)
    rv["vp"] = rv["verified_purchase"].astype(str).str.lower().eq("true").astype(float)
    rv["tl"] = rv["text"].fillna("").str.len()
    gi = rv.groupby("item_id")
    i_hv = gi["hv"].mean().reindex(range(N_ITEMS)).to_numpy()
    i_vp = gi["vp"].mean().reindex(range(N_ITEMS)).to_numpy()
    i_tl = gi["tl"].mean().reindex(range(N_ITEMS)).to_numpy()
    # 유저 이력에 같은 Manufacturer / 같은 (브랜드, 모델 번호) 상품이 있는가
    tru, tri = tr["user_id"].to_numpy(), tr["item_id"].to_numpy()
    um = set(zip(tru[manu[tri] >= 0], manu[tri][manu[tri] >= 0]))
    us_ = set(zip(tru[sib[tri] >= 0], sib[tri][sib[tri] >= 0]))
    rows = np.unique(np.r_[pp, nn])
    new = {
        "같은 Manufacturer 구매 이력": np.array([(a, b) in um for a, b in zip(u[rows], manu[i[rows]])], float),
        "같은 브랜드·모델 번호 구매 이력": np.array([(a, b) in us_ for a, b in zip(u[rows], sib[i[rows]])], float),
        "단종 표시": disc[i[rows]], "설명 길이": desc_len[i[rows]],
        "상품 리뷰 helpful_vote 평균": i_hv[i[rows]], "상품 리뷰 구매 인증 비율": i_vp[i[rows]], "상품 리뷰 길이 평균": i_tl[i[rows]],
    }
    pos_of = {r: k for k, r in enumerate(rows)}
    ip, in_ = np.array([pos_of[r] for r in pp]), np.array([pos_of[r] for r in nn])
    log(f"== 5) 안 쓴 데이터 항목의 경계 짝 AUC (0.5 = 정보 없음). 항목 보유율: Manufacturer {np.mean(manu >= 0):.0%}, "
        f"모델 번호 {np.mean(sib >= 0):.0%}, 설명 {np.mean(desc_len > 0):.0%}")
    for k, v in new.items():
        log(f"  {k:24s} AUC {pair_auc(v[ip], v[in_]):.3f} | 정답 평균 {np.nanmean(v[ip]):.3f}, 오답 평균 {np.nanmean(v[in_]):.3f}")

    # 6) 2단계 재정렬 (상위 50개)
    m50 = np.flatnonzero(rank < 50)
    fr = [f for f in feats if f not in LEAK]
    X = np.column_stack([F[fr].to_numpy(np.float32)[m50], s[m50], rank[m50]]).astype(np.float32)
    names = fr + ["v8_score", "v8_rank"]
    yy, uu = y[m50].astype(np.int8), u[m50]
    del F
    import xgboost as xgb

    half = np.isin(uu, np.random.default_rng(5).choice(usB, len(usB) // 2, replace=False))
    pred2 = np.zeros(len(m50))
    for h in (True, False):
        trn, tst = np.flatnonzero(half == h), np.flatnonzero(half != h)
        vu = np.unique(uu[trn])
        vsel = np.isin(uu[trn], np.random.default_rng(6).choice(vu, len(vu) // 5, replace=False))
        dtr = xgb.DMatrix(X[trn[~vsel]], yy[trn[~vsel]], feature_names=names)
        dva = xgb.DMatrix(X[trn[vsel]], yy[trn[vsel]], feature_names=names)
        p = {**R.XGB_PARAMS, "eta": 0.03, "seed": 0}
        mdl = xgb.train(p, dtr, 3000, evals=[(dva, "val")], early_stopping_rounds=150, verbose_eval=False)
        pred2[tst] = mdl.predict(xgb.DMatrix(X[tst], feature_names=names), iteration_range=(0, mdl.best_iteration + 1))
        log(f"  재정렬 모델 (학습 유저 {len(vu) - vsel.sum():,}행 기준 트리 {mdl.best_iteration + 1})")
    o2 = np.lexsort((-pred2, uu))
    f2 = np.r_[0, np.flatnonzero(uu[o2][1:] != uu[o2][:-1]) + 1]
    r2 = np.empty(len(o2), np.int64)
    r2[o2] = np.arange(len(o2)) - np.repeat(f2, np.diff(np.r_[f2, len(o2)]))
    h_new = pd.Series((yy == 1) & (r2 < K)).groupby(uu).sum().reindex(usB, fill_value=0).to_numpy(float)
    h_old = hu.to_numpy(float)
    log(f"== 6) 상위 50개 2단계 재정렬 (B 유저 절반씩 교차): V8 {h_old.sum() / den:.5f} → {h_new.sum() / den:.5f}")
    R.paired("재정렬 − V8", h_new, h_old, den_u.to_numpy(float))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
