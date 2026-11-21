"""실험 24 (최상윤) — 세 번째 시스템 신경망 재학습 + 예측 저장. 일반 방법론.

실험 23은 신경망으로 V9의 mlp16(기존 후보·기존 feature로 학습)을 그대로 썼음. 여기서는 F16x 학습 표본(기존 + L3AE-Qwen 새 후보)으로
신경망을 다시 학습 (V9와 같은 설정: 분위 변환 + 결측 표시, 512-256-128, AdamW·OneCycle, 시드 5, A 내부 10% 조기 종료).
  mlpX0   : V9 신경망과 같은 98 feature (FREEDOM 없음) — V9에서 혼합에 더 좋았던 구성
  mlpXall : 98 + FREEDOM 3 + 실험 23 'all' 새 feature 전부
XGBoost는 실험 23의 all·cand_probe 모델. 평가 B1 × fold 42·1·2 + 독립 3·4·5, 예측을 저장(이후 비중·조합 비교용).

    python .../sean237333_exp24_sys3mlp.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
import sean237333_exp23_sys3 as X23  # noqa: E402
import sean237333_xfeat as XF  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402
from sean237333_sys3_build import train_path  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
PDIR = X23.MDIR / "pred"
GRID = np.round(np.arange(0, 0.71, 0.1), 2)


def train_mlp(name, feats, val_users):
    d = X23.MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    if not (all((d / f"s{s}.pt").exists() for s in NN.MLP_SEEDS) and (d / "prep.pkl").exists()):
        paths = [train_path(o) for o in ALL_FOLDS]
        smp = []
        for q in paths:
            F = pd.read_pickle(q)
            F = F[~np.isin(F["user_id"].to_numpy(), val_users)]
            smp.append(F[feats].sample(min(150_000, len(F)), random_state=0))
            del F
        prep = NN.Prep().fit(pd.concat(smp).to_numpy(np.float32))
        pd.to_pickle(prep, d / "prep.pkl")
        Xs, ys, Xv, yv = [], [], None, None
        for j, q in enumerate(paths):
            F = pd.read_pickle(q)
            mv = np.isin(F["user_id"].to_numpy(), val_users)
            if j == 0:
                Xv, yv = prep.transform(F.loc[mv, feats].to_numpy(np.float32)), F.loc[mv, "y"].to_numpy(np.int8)
            Xs.append(prep.transform(F.loc[~mv, feats].to_numpy(np.float32)))
            ys.append(F.loc[~mv, "y"].to_numpy(np.int8))
            del F
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        del Xs, ys
        log(f"  [{name}] 학습 {len(Xtr):,}행 x {Xtr.shape[1]}열, 조기 종료용 {len(Xv):,}행")
        for s in NN.MLP_SEEDS:
            t = time.time()
            m, ep = NN.fit(Xtr, ytr, Xv, yv, s)
            torch.save(m.state_dict(), d / f"s{s}.pt")
            log(f"  [{name}] seed {s}: 에폭 {ep} ({time.time() - t:.0f}s)")
        del Xtr, ytr, Xv, yv
        torch.cuda.empty_cache()
    return NN.load_models(d)


def main() -> None:
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    PDIR.mkdir(parents=True, exist_ok=True)
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    featsF = feats0 + E14.NEW
    fall = featsF + X23.CONDS["all"][1]
    fprobe = featsF + X23.CONDS["cand_probe"][1]
    MLP = {"mlpX0": (train_mlp("mlpX0", feats0, val_users), feats0), "mlpXall": (train_mlp("mlpXall", fall, val_users), fall)}
    XGB = {nm: (X23.train(nm, fs, True, val_users, usB), fs) for nm, fs in (("all", fall), ("cand_probe", fprobe))}
    log(f"모델 준비 ({time.time() - t0:.0f}s)")
    train_df = load_train()
    st = XF.Static()
    res = {}
    for o in (42, 1, 2, 3, 4, 5):
        t = time.time()
        F, n_old = X23.eval_frame(o, A, B1, train_df, st)
        gt = gt_from_df(split_per_user(train_df, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        np.savez(PDIR / f"keys_o{o}.npz", u=u, i=i, n_old=n_old)
        P = {}
        for nm, (ms, fs) in XGB.items():
            P[nm] = X15.calibrate(np.mean([R.predict(m, F, fs, nt) for m, nt in ms], axis=0))
        for nm, ((prep, ms), fs) in MLP.items():
            P[nm] = X15.calibrate(NN.predict(ms, prep.transform(F[fs].to_numpy(np.float32))))
        mlp16 = NN.load_models(X15.MDIR / "mlp16")
        P["mlp16"] = X15.calibrate(NN.predict(mlp16[1], mlp16[0].transform(F[feats0].to_numpy(np.float32))))
        for k, v in P.items():
            np.save(PDIR / f"o{o}_{k}.npy", v.astype(np.float32))
        grp = "주" if o in (42, 1, 2) else "독립"
        r = res.setdefault(grp, {"den": np.zeros(len(B1))})
        r["den"] += dd
        for xn in XGB:
            for mn in ("mlpX0", "mlpXall", "mlp16"):
                for m_ in GRID:
                    k = f"{xn}+{mn} {m_:g}"
                    r[k] = r.get(k, 0) + hits(u, i, (1 - m_) * P[xn] + m_ * P[mn], gt1, B1)
        for mn in ("mlpX0", "mlpXall"):
            r[f"{mn} 단독"] = r.get(f"{mn} 단독", 0) + hits(u, i, P[mn], gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t:.0f}s)")
        del F
    z = np.load(OUTPUT_DIR / "sean237333_hits_exp23.npz")
    tot = {k: res["주"][k] + res["독립"][k] for k in res["주"]}
    for grp, r in list(res.items()) + [("fold 6개", tot)]:
        den = r["den"]
        if grp == "fold 6개":
            v9 = {m_: z[f"주_V9_{m_:g}"] + z[f"독립_V9_{m_:g}"] for m_ in GRID}
        else:
            v9 = {m_: z[f"{grp}_V9_{m_:g}"] for m_ in GRID}
        v9avg = sum(v9[m_] for m_ in (0.1, 0.2, 0.3, 0.4, 0.5)) / 5
        log(f"== [{grp}] V9: " + " ".join(f"{m_:g}:{v9[m_].sum() / den.sum():.5f}" for m_ in GRID)
            + f" | 신경망 단독 mlpX0 {r['mlpX0 단독'].sum() / den.sum():.5f}, mlpXall {r['mlpXall 단독'].sum() / den.sum():.5f}")
        for xn in XGB:
            for mn in ("mlpX0", "mlpXall", "mlp16"):
                log(f"  {xn}+{mn:7s} " + " ".join(f"{m_:g}:{r[f'{xn}+{mn} {m_:g}'].sum() / den.sum():.5f}" for m_ in GRID))
                avg = sum(r[f"{xn}+{mn} {m_:g}"] for m_ in (0.1, 0.2, 0.3, 0.4, 0.5)) / 5
                paired(f"[{grp}] {xn}+{mn} 비중 0.1~0.5 평균 − V9 같은 범위 평균", avg, v9avg, den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
