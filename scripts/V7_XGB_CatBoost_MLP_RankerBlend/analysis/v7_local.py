"""V7 설계 근거 — 신경망 랭커(MLP)를 V6 혼합(XGBoost 0.7 + CatBoost 0.3)에 섞으면 로컬 점수가 오르는가.

V6 로컬 비교와 같은 방식·같은 유저입니다 (analysis/v6_local.py):
  학습 = fold 42·1·2의 A 유저 중 정답이 후보에 있는 유저, 평가 = fold 42의 B 유저, 조기 종료도 fold 42 B 유저 (V3~V6와 같음).
XGBoost·CatBoost의 B 유저 예측은 V6가 저장한 것(outputs/V6_local/)을 그대로 쓰고, 신경망만 새로 학습합니다.
신경망 모델·예측은 outputs/V7_local/에 저장하고, 다시 실행하면 재사용합니다.

    python scripts/V7_XGB_CatBoost_MLP_RankerBlend/analysis/v7_local.py
"""
import sys
import time

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import nn_ranker as NN  # noqa: E402
import ranker as R  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

D6, D = OUTPUT_DIR / "V6_local", OUTPUT_DIR / "V7_local"
SEEDS = (42, 43)  # XGBoost·CatBoost (V6 로컬 예측)
MLP_SEEDS = (42, 43, 44, 45, 46)  # 신경망은 한 개 학습이 1분 미만이라 시드 5개 평균 (처음 실행은 2개, results/V7_local_2seeds.log)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}")


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    D.mkdir(exist_ok=True)
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)
    train_paths = []
    for o in (42, 1, 2):
        R.load_train_part(R.halves(o, None, A)[0])
        train_paths.append(R.halves(o, None, A)[0].with_name(R.halves(o, None, A)[0].stem + "pos.pkl"))
    hb = R.halves(SEED, None, A)[1]
    dva_path = hb.with_name(hb.stem + "pos.pkl")
    feats = R.feats_of(pd.read_pickle(train_paths[0]).iloc[:5], "raw")

    # 1) 신경망 학습 (분위 변환 기준은 학습 표본으로)
    prep_path = D / "prep.pkl"
    todo = [s for s in MLP_SEEDS if not (D / f"mlp_s{s}.pt").exists()]
    if todo or not prep_path.exists():
        t = time.time()
        if prep_path.exists():
            prep = pd.read_pickle(prep_path)
        else:
            smp = pd.concat([pd.read_pickle(q)[feats].sample(400_000, random_state=0) for q in train_paths])
            prep = NN.Prep().fit(smp.to_numpy(np.float32))
            pd.to_pickle(prep, prep_path)
            del smp
        Xs, ys = [], []
        for q in train_paths:
            F = pd.read_pickle(q)
            Xs.append(prep.transform(F[feats].to_numpy(np.float32)))
            ys.append(F["y"].to_numpy(np.int8))
            del F
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        del Xs, ys
        V = pd.read_pickle(dva_path)
        Xva, yva = prep.transform(V[feats].to_numpy(np.float32)), V["y"].to_numpy(np.int8)
        del V
        log(f"[mlp] 학습 {len(Xtr):,}행 x {Xtr.shape[1]}열 (분위 변환·결측 표시), 조기 종료용 {len(Xva):,}행 ({time.time() - t:.0f}s)")
        for s in todo:
            t = time.time()
            m, ep = NN.fit(Xtr, ytr, Xva, yva, seed=s, log=log)
            NN.save(m, D / f"mlp_s{s}.pt")
            (D / f"mlp_s{s}.epochs").write_text(str(ep))
            log(f"[mlp] seed {s}: 가장 좋은 에폭 {ep} ({time.time() - t:.0f}s)")
        del Xtr, ytr, Xva, yva
    prep = pd.read_pickle(prep_path)

    # 2) B 유저 예측 (V6와 같은 후보·같은 순서)
    u, i = np.load(D6 / "ob_ui.npy")
    need = [s for s in MLP_SEEDS if not (D / f"pred_mlp_s{s}.npy").exists()]
    if need:
        t = time.time()
        OB = R.load(hb)
        assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
        Xt = prep.transform(OB[feats].to_numpy(np.float32))
        del OB
        for s in need:
            np.save(D / f"pred_mlp_s{s}.npy", NN.predict([NN.load(D / f"mlp_s{s}.pt", prep.dim)], Xt))
        del Xt
        log(f"[mlp] B 유저 {len(u):,}행 예측 ({time.time() - t:.0f}s)")

    P = {f"{k}_s{s}": np.load(D6 / f"pred_{k}_s{s}.npy") for k in ("xgb", "cat") for s in SEEDS}
    P.update({f"mlp_s{s}": np.load(D / f"pred_mlp_s{s}.npy") for s in MLP_SEEDS})
    avg = {k: np.mean([P[f"{k}_s{s}"] for s in SEEDS], axis=0) for k in ("xgb", "cat")}
    avg["mlp"] = np.mean([P[f"mlp_s{s}"] for s in MLP_SEEDS], axis=0)
    mlp2 = np.mean([P[f"mlp_s{s}"] for s in SEEDS], axis=0)  # 처음 실행과 같은 시드 2개 (비교용)
    avg["v6"] = 0.7 * avg["xgb"] + 0.3 * avg["cat"]

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)

    def rc(h):
        return h.sum() / den.sum()

    # 3) 단독 점수
    log("== 단독 (fold 42 B 유저, XGBoost·CatBoost 시드 2개, 신경망 시드 5개 예측 평균)")
    H = {k: hits(v) for k, v in avg.items()}
    log(f"  mlp 시드별: {' / '.join(f'{rc(hits(P[f"mlp_s{s}"])):.5f}' for s in MLP_SEEDS)} | 시드 2개 평균 {rc(hits(mlp2)):.5f}")
    for k in ("xgb", "cat", "mlp", "v6"):
        log(f"  {k:4s}: {rc(H[k]):.5f}" + ("  (V6 혼합 = XGBoost 0.7 + CatBoost 0.3, 기준)" if k == "v6" else ""))

    # 4) 다양성
    log("== 다양성 (로짓 상관, 유저당 top-20 겹침)")
    lg = {k: logit(v) for k, v in avg.items()}
    tops = {k: R.top_k(u, i, v) for k, v in avg.items()}

    def overlap(a, b):
        return np.mean([len(set(tops[a].get(int(x), [])) & set(tops[b].get(int(x), []))) for x in usB])

    for a, b in (("xgb", "cat"), ("xgb", "mlp"), ("cat", "mlp"), ("v6", "mlp")):
        log(f"  {a} vs {b}: 상관 {np.corrcoef(lg[a], lg[b])[0, 1]:.4f}, top-20 겹침 {overlap(a, b):.2f}/20")

    # 5) V6 혼합에 신경망을 비중 m으로 섞기. m은 B 유저 절반에서 고르고 나머지 절반에서 평가 (교차)
    log("== V6 혼합 + 신경망: (1 − m)·V6 + m·MLP. 기준 = V6 혼합")
    grid = np.round(np.arange(0, 0.51, 0.05), 2)
    hw = {m: hits((1 - m) * avg["v6"] + m * avg["mlp"]) for m in grid}
    log("  " + " ".join(f"{m:g}:{rc(hw[m]):.5f}" for m in grid))
    half = np.random.default_rng(7).random(len(usB)) < 0.5
    pick = {nm: max(grid, key=lambda m: hw[m][mm].sum() / den[mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
    h_cv = np.where(half, hw[pick["뒤"]], hw[pick["앞"]])
    log(f"  교차 선택: 앞 절반이 고른 m={pick['앞']:g}, 뒤 절반이 고른 m={pick['뒤']:g} → {rc(h_cv):.5f}")
    R.paired("교차 선택 비중 V6+MLP − V6", h_cv, H["v6"], den)
    for m in (0.1, 0.2):
        R.paired(f"고정 비중 m={m:g} V6+MLP − V6", hw[m], H["v6"], den)
    np.save(OUTPUT_DIR / "kwonyeonghun_hitsB_V7_cv.npy", np.stack([usB, h_cv, den]))


if __name__ == "__main__":
    main()
