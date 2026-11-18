"""진단 (최상윤) — 학습(로컬) 조건과 제출(test) 조건의 차이. 기존 캐시만 사용, 새 feature 생성 없음.

같은 유저(B1)를 세 조건에서 비교:
  L  = 로컬: fold 42의 B 절반 (관측 이력 90%, 랭커가 학습한 조건과 같음)
  T  = 제출 raw: test feature (관측 이력 100%)를 그대로 예측
  Tq = 제출 Q: test feature를 분위 매핑으로 L 분포에 맞춘 뒤 예측 (V4~V7 방식)
  Pk = 서브샘플 k: 이력 90% 분할 k의 feature로 예측 (V7 캐시, 유저 절반 교차 적합)
  P  = 서브샘플 8개 평균, F = 0.5·Tq(V7 Q 캐시) + 0.5·P (V7 제출 그대로)
랭커: 실험 9의 A 유저 모델(fold 8개, 시드 42·43·44). B1은 B 유저라 학습에 쓰이지 않음.

항목: (1) feature 분포 차이(표준화 평균 차, KS)와 분위 매핑 후 잔여 차이, (2) 관측 이력 길이,
      (3) top-20 출처 구성, (4) 점수 분포, (5) 조건 간 top-20 겹침, (6) 이력 길이별 변화,
      (7) F에서 새로 들어온/빠진 상품의 특성 (인기도, 출처 수, rp3 순위).
정답 라벨은 L에서만 존재 (test 정답 없음). 그래서 이 진단은 '무엇이 달라지는가'까지만 보고, 개선 여부는 별도 검증 필요.

    python .../sean237333_diag_trainsub.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
from features import BIT, SOURCES  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import ROUNDS, SEEDS, setup, split_b, user_rank  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
BINS = [10, 12, 14, 18, 25, 40, 10_000]
LABELS = ["11-12", "13-14", "15-18", "19-25", "26-40", "41+"]
OLD_BIT = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]
TEXT_BITS = BIT["lsa_50"] | BIT["lsa_100"] | BIT["st_50"] | BIT["st_100"]


def topmask(u, score):
    return user_rank(u, score) <= K


def frame_top(df, score):
    """df(user_id, item_id, src 포함)에서 유저별 top-20 행만."""
    m = topmask(df["user_id"].to_numpy(), score)
    return df.loc[m, ["user_id", "item_id", "src"]].assign(score=score[m], src=lambda d: d["src"].astype(np.int64))


def describe_top(name, T, pop, rows):
    src = T["src"].to_numpy().astype(np.int64)
    r = {"조건": name, "top-20 평균 점수": T["score"].mean(), "1위 점수 중앙": T.groupby("user_id")["score"].max().median(),
         "20위 점수 중앙": T.groupby("user_id")["score"].min().median(),
         "새 출처 비율(rp3·ease·ord 밖)": np.mean((src & OLD_BIT) == 0),
         "텍스트 출처로만": np.mean((src > 0) & ((src & ~TEXT_BITS) == 0)),
         "평균 출처 수": np.mean([bin(int(s)).count("1") for s in src]),
         "인기도 중앙(구매 수)": np.median(pop[T["item_id"].to_numpy()]),
         "비인기(≤50) 비율": np.mean(pop[T["item_id"].to_numpy()] <= 50)}
    for nm, *_ in SOURCES:
        r[f"src:{nm}"] = np.mean((src & BIT[nm]) != 0)
    rows.append(r)


def keyset(T):
    return set((T["user_id"].to_numpy().astype(np.int64) * 100000 + T["item_id"].to_numpy()).tolist())


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    pop = np.bincount(train["item_id"], minlength=train["item_id"].max() + 1).astype(np.float64)
    models = []
    for sd in SEEDS:
        m = xgb.Booster()
        m.load_model(OUTPUT_DIR / "sean237333_V6_exp9_f8" / f"seed{sd}.json")
        models.append(m)

    L = R.load(R.halves(42, None, A)[1])
    L = L[np.isin(L["user_id"].to_numpy(), B1)].reset_index(drop=True)
    T = R.load(R.halves(None, None, A)[1])
    T = T[np.isin(T["user_id"].to_numpy(), B1)].reset_index(drop=True)
    feats = R.feats_of(L.iloc[:5], "raw")
    log(f"L {len(L):,}행 ({len(L) / len(B1):.0f}/유저), T {len(T):,}행 ({len(T) / len(B1):.0f}/유저) ({time.time() - t0:.0f}s)")

    # (1) feature 분포 차이 — 분위 매핑 대상 열(순위·정규화 열 제외)과 전체
    cols = [c for c in feats if not c.startswith(("r_", "z_"))]
    rng = np.random.default_rng(0)
    si, ti = rng.choice(len(L), 300_000, replace=False), rng.choice(len(T), 300_000, replace=False)
    Tq = T.copy()
    R.qmap(Tq, L.iloc[rng.choice(len(L), min(1_500_000, len(L)), replace=False)], cols)
    drift = []
    for c in feats:
        a, b, bq = L[c].to_numpy()[si], T[c].to_numpy()[ti], Tq[c].to_numpy()[ti]
        sd = np.nanstd(a) + 1e-12
        fa, fb, fq = a[np.isfinite(a)], b[np.isfinite(b)], bq[np.isfinite(bq)]
        drift.append({"feature": c, "qmap 대상": c in cols, "SMD (T−L)/sd": (np.nanmean(b) - np.nanmean(a)) / sd,
                      "KS T": ks_2samp(fa, fb).statistic if len(fa) and len(fb) else np.nan,
                      "SMD 매핑 후": (np.nanmean(bq) - np.nanmean(a)) / sd,
                      "KS 매핑 후": ks_2samp(fa, fq).statistic if len(fa) and len(fq) else np.nan})
    D = pd.DataFrame(drift).sort_values("KS T", ascending=False)
    D.to_csv(OUTPUT_DIR / "sean237333_diag_drift.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    log("== (1) feature 분포 차이 상위 20 (KS 기준)\n" + D.head(20).round(4).to_string(index=False))
    log(f"  KS>0.1 feature: 원본 {int((D['KS T'] > 0.1).sum())}개 → 분위 매핑 후 {int((D['KS 매핑 후'] > 0.1).sum())}개 "
        f"(매핑 제외 r_·z_ 열 중 KS>0.1: {int(((D['KS T'] > 0.1) & ~D['qmap 대상']).sum())}개)")

    # (2) 관측 이력 길이
    tr42, _ = split_per_user(train, seed=42)
    hL = tr42.groupby("user_id").size().reindex(B1).to_numpy()
    hT = train.groupby("user_id").size().reindex(B1).to_numpy()
    log(f"== (2) 관측 이력 길이 (B1): 로컬 평균 {hL.mean():.2f} / 제출 {hT.mean():.2f} (비율 {np.mean(hT / hL):.3f}), "
        f"유저당 후보 L {len(L) / len(B1):.1f} / T {len(T) / len(B1):.1f}")

    # 예측
    pL = np.mean([R.predict(m, L, feats, ROUNDS) for m in models], axis=0)
    pT = np.mean([R.predict(m, T, feats, ROUNDS) for m in models], axis=0)
    pTq = np.mean([R.predict(m, Tq, feats, ROUNDS) for m in models], axis=0)
    del Tq
    log(f"  예측 완료 ({time.time() - t0:.0f}s)")

    # V7 제출의 P·F (캐시) — B1 유저만
    Q = pd.read_pickle(OUTPUT_DIR / "sean237333_V7_Q_raw.pkl")
    Q = Q[np.isin(Q.index.to_numpy() // 100000, B1)]
    acc, Ps = None, {}
    for s in FOLDS:
        Pk = pd.read_pickle(OUTPUT_DIR / f"sean237333_V7_P{s}_raw.pkl")
        Pk = Pk[np.isin(Pk.index.to_numpy() // 100000, B1)]
        if s in (42, 1):
            Ps[s] = Pk
        acc = Pk if acc is None else pd.concat([acc, Pk]).groupby(level=0).agg(pred=("pred", "sum"), old=("old", "max"))
    acc["pred"] /= len(FOLDS)
    M = Q.join(acc, how="outer", lsuffix="_q", rsuffix="_p")
    fF = 0.5 * M["pred_q"].fillna(0).to_numpy() + 0.5 * M["pred_p"].fillna(0).to_numpy()
    srcT = pd.Series(T["src"].to_numpy().astype(np.int64), index=R._key(T))
    srcL = pd.Series(L["src"].to_numpy().astype(np.int64), index=R._key(L))

    def as_frame(index, score, src_lookup):
        k = np.asarray(index)
        src = src_lookup.reindex(k).fillna(0).astype(np.int64).to_numpy()  # test 후보에 없는 서브샘플 후보는 출처 0
        return pd.DataFrame({"user_id": k // 100000, "item_id": k % 100000, "src": src}), score

    tops = {"L 로컬": frame_top(L, pL), "T 제출 raw": frame_top(T, pT), "Tq 제출 Q(분위 매핑)": frame_top(T, pTq)}
    for s, Pk in Ps.items():
        f, sc = as_frame(Pk.index, Pk["pred"].to_numpy(), srcT)
        tops[f"P{s} 서브샘플 하나"] = frame_top(f, sc)
    f, sc = as_frame(acc.index, acc["pred"].to_numpy(), srcT)
    tops["P 서브샘플 8개 평균"] = frame_top(f, sc)
    f, sc = as_frame(M.index, fF, srcT)
    tops["F 최종 0.5Q+0.5P (V7)"] = frame_top(f, sc)

    # (3)(4) 출처 구성·점수 분포
    rows = []
    for name, Tp in tops.items():
        describe_top(name, Tp, pop, rows)
    S = pd.DataFrame(rows).set_index("조건")
    S.T.round(4).to_csv(OUTPUT_DIR / "sean237333_diag_top20.csv", encoding="utf-8-sig")
    log("== (3)(4) top-20 구성·점수\n" + S.iloc[:, :9].round(4).to_string())
    log("  출처별 top-20 포함 비율\n" + S.iloc[:, 9:].T.round(3).to_string())

    # (5) 조건 간 top-20 겹침 (유저당 평균, 20개 중)
    names = list(tops)
    ks = {n: keyset(tops[n]) for n in names}
    O = pd.DataFrame([[len(ks[a] & ks[b]) / len(B1) for b in names] for a in names], index=names, columns=names)
    log("== (5) top-20 겹침 (유저당 평균, 20개 중)\n" + O.round(2).to_string())

    # (6) 이력 길이별: T→F에서 바뀐 개수, 새 출처 비율
    bins = pd.cut(pd.Series(hT, index=B1), BINS, labels=LABELS)
    rows = []
    for lab in LABELS:
        us = set(B1[(bins == lab).to_numpy()].tolist())
        if not us:
            continue
        def sub(n):
            Tp = tops[n]
            return Tp[Tp["user_id"].isin(us)]
        kT, kF, kQ = keyset(sub("T 제출 raw")), keyset(sub("F 최종 0.5Q+0.5P (V7)")), keyset(sub("Tq 제출 Q(분위 매핑)"))
        r = {"이력": lab, "유저": len(us), "T→Tq 변경/유저": (20 * len(us) - len(kT & kQ)) / len(us),
             "T→F 변경/유저": (20 * len(us) - len(kT & kF)) / len(us)}
        for n in ("L 로컬", "T 제출 raw", "F 최종 0.5Q+0.5P (V7)"):
            r[f"새 출처 {n.split()[0]}"] = np.mean((sub(n)["src"].to_numpy() & OLD_BIT) == 0)
            r[f"인기도 중앙 {n.split()[0]}"] = np.median(pop[sub(n)["item_id"].to_numpy()])
        rows.append(r)
    log("== (6) 이력 길이별\n" + pd.DataFrame(rows).round(3).to_string(index=False))

    # (7) T(raw) 대비 F에서 들어온/빠진 상품
    kT, kF = ks["T 제출 raw"], ks["F 최종 0.5Q+0.5P (V7)"]
    tin, tout = np.array(sorted(kF - kT)), np.array(sorted(kT - kF))
    rp3rank = pd.Series(user_rank(T["user_id"].to_numpy(), T["s_rp3"].to_numpy()), index=R._key(T))
    rows = []
    for name, ksel in (("F에 새로 들어옴", tin), ("F에서 빠짐", tout)):
        it = ksel % 100000
        srcs = srcT.reindex(ksel).fillna(0).astype(np.int64).to_numpy()
        rows.append({"구분": name, "개수/유저": len(ksel) / len(B1), "인기도 중앙": np.median(pop[it]),
                     "비인기(≤50)": np.mean(pop[it] <= 50), "test 후보 아님(서브샘플에만)": np.mean(srcs == 0),
                     "새 출처": np.mean((srcs & OLD_BIT) == 0), "평균 출처 수": np.mean([bin(int(s)).count('1') for s in srcs]),
                     "rp3 순위 중앙(test)": np.nanmedian(rp3rank.reindex(ksel).to_numpy())})
    log("== (7) T(raw) → F(V7 최종)에서 바뀐 상품\n" + pd.DataFrame(rows).round(3).to_string(index=False))

    # 로컬 기준 참고: L에서 top-20 정답 상품의 특성 (정답이 어떤 상품인지)
    yL = L["y"].to_numpy() > 0
    mL = topmask(L["user_id"].to_numpy(), pL)
    log(f"== 참고 (로컬 L): 후보 안 정답의 인기도 중앙 {np.median(pop[L['item_id'].to_numpy()[yL]]):.0f}, "
        f"top-20 적중의 인기도 중앙 {np.median(pop[L['item_id'].to_numpy()[yL & mL]]):.0f}, "
        f"top-20 적중 중 새 출처 {np.mean((L['src'].to_numpy().astype(np.int64)[yL & mL] & OLD_BIT) == 0):.3f}, "
        f"후보 안 정답 중 새 출처 {np.mean((L['src'].to_numpy().astype(np.int64)[yL] & OLD_BIT) == 0):.3f}")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
