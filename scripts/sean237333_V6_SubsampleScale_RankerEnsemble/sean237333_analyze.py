"""V6 분석 (최상윤) — 재현 확인, 1-1 정답 순위 분포, 1-2 후보 출처 기여도.

    python .../sean237333_analyze.py repro   # 재현 확인: 팀원 V3 로컬 점수(0.07742)와 같은 절차
    python .../sean237333_analyze.py         # 1-1 정답 순위 분포, 1-2 후보 출처 기여도 (B1)

- 랭커: V4와 같은 모델 (A 유저, fold 42·1·2로 학습한 XGBoost 시드 42·43·44, outputs/V3_raw_r1800_all)
- 평가: fold 42의 B 유저. 재현 확인은 팀원 기록과 같은 조건(B 전체), 1-1·1-2 분석은 B1(개발용)만 사용.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import xgboost as xgb  # noqa: E402
from features import BIT, SOURCES  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import (ROUNDS, SEEDS, hits, setup, split_b, train_parts_frame, user_rank,  # noqa: E402
                              xgb_models)

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402

RANK_BINS = [(1, 20), (21, 30), (31, 50), (51, 100), (101, 200), (201, 10**9)]
LEN_BINS = [(12, 13), (14, 14), (15, 18), (19, 25), (26, 10**9)]
# 같은 모델의 top-50·top-100 비트를 모델 단위로 묶음
MODEL_GROUPS = {}
for name, *_ in SOURCES:
    MODEL_GROUPS.setdefault(name.rsplit("_", 1)[0], []).append(name)


def load_models(parts, feats, eval_users):
    """A 유저로만 학습한 랭커 (1,800 rounds 고정, 시드 42·43·44). 없으면 학습 후 저장.

    주의: V4의 제출용 랭커(outputs/V3_raw_r1800_all)는 final()에서 A·B 절반을 모두 학습에 쓰므로
    B 유저 평가에 쓰면 안 된다 (11/17 22:20 발견 — 이 함수의 첫 버전이 그 모델을 써서 결과가 부풀려졌음).
    """
    F = train_parts_frame(parts, eval_users=eval_users)
    users = F["user_id"].unique()
    return xgb_models(F, feats, "xgb_raw_A"), users


def repro_check():
    """팀원 V3 로컬 점수(0.07742)와 같은 방식으로 재현 확인 (V3/analysis/v3_check.py와 동일한 절차).

    주의: 이 방식은 early stopping을 평가 대상인 B 유저의 정답으로 하므로 약간 낙관적이다.
    재현 판정에만 쓰고, 이후 실험의 기준점으로는 쓰지 않는다 (기준점은 1,800 rounds 고정 모델의 B1 점수).
    """
    A, gt, usB, den, parts, evalB = setup()
    trainA = pd.concat([pd.read_pickle(q) for q in parts], ignore_index=True)
    feats = R.feats_of(trainA, "raw")
    dtr = R.dmat(trainA, feats)
    n = len(trainA)
    del trainA
    OB = R.load(evalB)
    dva = R.dmat(R.with_pos(OB), feats, ref=dtr)
    log(f"[재현 확인] 학습 {n:,}행, feature {len(feats)}개 | B 후보 상한 {OB['y'].sum() / den.sum():.4f}  (팀원: 13,230,663행, 98개, 0.2838)")
    hs = []
    for seed in (42, 43):
        t = time.time()
        m, nt = R.fit(dtr, seed, dva)
        hs.append(hits(OB["user_id"].to_numpy(), OB["item_id"].to_numpy(), R.predict(m, OB, feats, nt), gt, usB))
        log(f"  seed {seed}: Recall@20 {hs[-1].sum() / den.sum():.5f}  trees {nt}  ({time.time() - t:.0f}s)")
    h = np.mean(hs, axis=0)
    log(f"== 재현 V3 Recall@20 = {h.sum() / den.sum():.5f}   (팀원 V3: 0.07742 = seed 42 0.07724 / 43 0.07761)")
    np.save(OUTPUT_DIR / "sean237333_hitsB_V3repro.npy", np.stack([usB, h, den]))


def main():
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    if len(sys.argv) > 1 and sys.argv[1] == "repro":
        repro_check()
        return
    t0 = time.time()
    A, gt, usB, den, parts, evalB = setup()
    FB = R.load(evalB)
    feats = R.feats_of(FB.iloc[:5], "raw")
    uB, iB = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
    models, train_users = load_models(parts, feats, usB)
    leak = np.intersect1d(train_users, usB)
    assert len(leak) == 0, f"평가 유저 {len(leak)}명이 랭커 학습에 포함됨 — 누수"
    log(f"  누수 검사 통과: 랭커 학습 유저 {len(train_users):,}명 중 B 유저 0명")
    preds = [R.predict(m, FB, feats, ROUNDS) for m in models]
    pred = np.mean(preds, axis=0)
    log(f"준비 {time.time() - t0:.0f}s | B 유저 {len(usB):,}명, 후보 {len(FB):,}행, feature {len(feats)}개")

    # ── 0. 새 로컬 기준점 (A 유저로만 학습, 1,800 rounds 고정) ──
    log("== 0. 새 로컬 기준점 후보 (참고: B 전체. 공식 기준점은 아래 B1 값)")
    for sd, p in zip(SEEDS, preds):
        h = hits(uB, iB, p, gt, usB)
        log(f"  seed {sd}: Recall@20 {h.sum() / den.sum():.5f}")
    hB = hits(uB, iB, pred, gt, usB)
    log(f"  시드 3개 평균 예측: Recall@20 {hB.sum() / den.sum():.5f}   (재현 판정용 0.07695와는 절차가 달라 직접 비교하지 않음)")
    np.save(OUTPUT_DIR / "sean237333_hitsB_baseline.npy", np.stack([usB, hB, den]))

    # ── 1-1·1-2는 B1만 ──
    B1, B2 = split_b(usB)
    m1 = np.isin(uB, B1)
    F1 = FB.loc[m1, ["user_id", "item_id", "y", "src"]].copy()
    F1["rank"] = user_rank(uB[m1], pred[m1])
    gt1 = {u: gt[u] for u in B1}
    n_ans = sum(len(v) for v in gt1.values())
    den1 = sum(min(len(v), K) for v in gt1.values())
    pos = F1[F1["y"] == 1]
    log(f"== 1-1. 정답 순위 분포 (B1 {len(B1):,}명, 정답 {n_ans:,}개, Recall 분모 {den1:,})")
    for k in (20, 30, 50, 100, 200, 10**9):
        nm = "전체 후보" if k == 10**9 else f"@{k}"
        log(f"  Recall{nm:>7s} = {(pos['rank'] <= k).sum() / den1:.5f}")
    log("  순위 구간별 정답 수 (전체 정답 대비 / 후보 안 정답 대비)")
    for lo, hi in RANK_BINS:
        c = int(((pos["rank"] >= lo) & (pos["rank"] <= hi)).sum())
        label = f"{lo}~{hi}위" if hi < 10**9 else f"{lo}위 이하"
        log(f"    {label:>10s}: {c:6,}  ({c / n_ans * 100:5.1f}% / {c / len(pos) * 100:5.1f}%)")
    miss = n_ans - len(pos)
    log(f"    {'후보 밖':>10s}: {miss:6,}  ({miss / n_ans * 100:5.1f}%)")
    log(f"  후보 안 정답 중 top-20 진입: {(pos['rank'] <= K).mean() * 100:.1f}%")
    hit_users = set(pos.loc[pos["rank"] <= K, "user_id"])
    cand_users = set(pos["user_id"])
    log(f"  top-20에 정답이 하나도 없는 유저: {(1 - len(hit_users) / len(B1)) * 100:.1f}%")
    log(f"  후보에 정답이 하나도 없는 유저: {(1 - len(cand_users) / len(B1)) * 100:.1f}%")

    n_full = load_train().groupby("user_id").size()
    log("  이력 길이별 (전체 train 기준 이력 수)")
    for lo, hi in LEN_BINS:
        us = [u for u in B1 if lo <= n_full[u] <= hi]
        if not us:
            continue
        g = {u: gt1[u] for u in us}
        d = sum(min(len(v), K) for v in g.values())
        p_u = pos[pos["user_id"].isin(us)]
        label = f"{lo}~{hi}" if hi < 10**9 else f"{lo}+"
        log(f"    이력 {label:>6s}: 유저 {len(us):5,}  Recall@20 {(p_u['rank'] <= K).sum() / d:.4f}  "
            f"@100 {(p_u['rank'] <= 100).sum() / d:.4f}  후보 상한 {len(p_u) / d:.4f}  "
            f"후보 안 정답 순위 중앙값 {p_u['rank'].median() if len(p_u) else float('nan'):.0f}")

    # ── 1-2. 후보 출처 기여도 (B1) ──
    log("== 1-2. 후보 출처 기여도 (B1, 모델 단위)")
    src = F1["src"].to_numpy()
    psrc = pos["src"].to_numpy()
    top = F1["rank"].to_numpy() <= K
    top_pos = pos["rank"].to_numpy() <= K
    rows = []
    for g, names in MODEL_GROUPS.items():
        bits = 0
        for nm in names:
            bits |= BIT[nm]
        others = 0
        for g2, names2 in MODEL_GROUPS.items():
            if g2 != g:
                for nm in names2:
                    others |= BIT[nm]
        inc = (src & bits) != 0
        only = inc & ((src & others) == 0)
        pinc = (psrc & bits) != 0
        ponly = pinc & ((psrc & others) == 0)
        rows.append({
            "모델": g, "유저당 후보": inc.sum() / len(B1), "단독 전용 후보/유저": only.sum() / len(B1),
            "단독 Recall(후보)": pinc.sum() / den1, "고유 정답": int(ponly.sum()), "한계 Recall": ponly.sum() / den1,
            "고유 정답의 top-20 진입": int((ponly & top_pos).sum()),
            "top-20 적중 중 이 출처 포함": (pinc & top_pos).sum() / max(top_pos.sum(), 1),
            "단독 전용 후보의 정답률(%)": ponly.sum() / max(only.sum(), 1) * 100,
        })
    tab = pd.DataFrame(rows).sort_values("한계 Recall", ascending=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        log("\n" + tab.to_string(index=False))
    tab.to_csv(OUTPUT_DIR / "sean237333_V6_source_contrib.csv", index=False, encoding="utf-8-sig")
    F1.to_pickle(OUTPUT_DIR / "sean237333_V6_B1_ranks.pkl")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
