"""실험 25 (최상윤) — V10 구성 + CatBoost (세 번째 랭커). 일반 방법론.

근거: 권영훈 V9에서 학습 fold 16 → 32개일 때 XGBoost·신경망은 포화, CatBoost만 +2.9% — 대칭 트리라 다른 오류를 냄.
학습: F16x 학습 표본(A 유저 × fold 16개, 기존 + L3AE-Qwen 새 후보, 오답 20%), feature = V10 'all' 127개,
      CatBoost 설정은 실험 8(V6)과 같음 (Logloss, 깊이 8 대칭 트리, lr 0.06, l2 10, GPU), A 내부 10% 유저로 조기 종료(정체 150),
      시드 42·43, 확률 보정 r=0.2.
평가: B1 × fold 42·1·2 + 독립 3·4·5. XGBoost('all')·신경망(mlpXall) 예측은 실험 24 저장본 재사용.
  비교: V10 구성 (0.6·XGBoost + 0.4·신경망) vs 3자 (XGBoost·신경망·CatBoost) — 비중 격자, B1 반분 교차 선택, 비중 평균.

    python .../sean237333_exp25_cat.py
"""
import shutil
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
import sean237333_exp23_sys3 as X23  # noqa: E402
import sean237333_exp24_sys3mlp as X24  # noqa: E402
import sean237333_xfeat as XF  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402
from sean237333_sys3_build import train_path  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

CAT_PARAMS = dict(loss_function="Logloss", eval_metric="Logloss", learning_rate=0.06, depth=8, l2_leaf_reg=10,
                  border_count=254, task_type="GPU", devices="0", thread_count=12, verbose=500, allow_writing_files=False)
SEEDS = (42, 43)
ASCII_TMP = Path(tempfile.gettempdir()) / "sean237333_cat25"   # CatBoost는 한글 경로에 저장 못 함 → ASCII 경로 경유
MDIR = X23.MDIR / "catAll"
PDIR = X24.PDIR


def train_cat(feats, val_users):
    from catboost import CatBoostClassifier, Pool

    MDIR.mkdir(parents=True, exist_ok=True)
    ASCII_TMP.mkdir(exist_ok=True)
    if all((MDIR / f"seed{s}.cbm").exists() for s in SEEDS):
        return load_cat()
    Xs, ys, vs = [], [], []
    for o in ALL_FOLDS:
        F = pd.read_pickle(train_path(o))
        Xs.append(F[feats].to_numpy(np.float32))
        ys.append(F["y"].to_numpy(np.float32))
        vs.append(np.isin(F["user_id"].to_numpy(), val_users))
        del F
    X, y, v = np.concatenate(Xs), np.concatenate(ys), np.concatenate(vs)
    del Xs, ys, vs
    log(f"  [cat] 학습 {int((~v).sum()):,}행, 조기 종료용 {int(v.sum()):,}행 x {X.shape[1]}열")
    tr_pool, va_pool = Pool(X[~v], y[~v]), Pool(X[v], y[v])
    del X, y
    for s in SEEDS:
        q = MDIR / f"seed{s}.cbm"
        if q.exists():
            continue
        t = time.time()
        m = CatBoostClassifier(**CAT_PARAMS, iterations=6000, od_type="Iter", od_wait=150, use_best_model=True, random_seed=s)
        m.fit(tr_pool, eval_set=va_pool)
        tmp = ASCII_TMP / q.name
        m.save_model(str(tmp))
        shutil.copy(tmp, q)
        log(f"  [cat] seed {s}: 트리 {m.tree_count_}개 ({time.time() - t:.0f}s)")
        del m
    del tr_pool, va_pool
    return load_cat()


def load_cat():
    from catboost import CatBoostClassifier

    out = []
    for s in SEEDS:
        tmp = ASCII_TMP / f"load_seed{s}.cbm"
        shutil.copy(MDIR / f"seed{s}.cbm", tmp)
        m = CatBoostClassifier()
        m.load_model(str(tmp))
        out.append(m)
    return out


def main() -> None:
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    fall = feats0 + E14.NEW + X23.CONDS["all"][1]
    cats = train_cat(fall, val_users)
    log(f"CatBoost 준비 ({time.time() - t0:.0f}s)")
    train_df = load_train()
    st = None
    grid = [(wm, wc) for wm, wc in product((0.2, 0.3, 0.4, 0.5), (0.0, 0.1, 0.2, 0.3, 0.4)) if wm + wc <= 0.8]
    res = {}
    for o in (42, 1, 2, 3, 4, 5):
        t = time.time()
        pc_path = PDIR / f"o{o}_catAll.npy"
        z = np.load(PDIR / f"keys_o{o}.npz")
        u, i = z["u"], z["i"]
        if not pc_path.exists():
            st = st or XF.Static()
            F, _ = X23.eval_frame(o, A, B1, train_df, st)
            assert np.array_equal(F["user_id"].to_numpy(), u)
            Xe = F[fall].to_numpy(np.float32)
            del F
            pc = X15.calibrate(np.mean([m.predict_proba(Xe)[:, 1] for m in cats], axis=0))
            np.save(pc_path, pc.astype(np.float32))
            del Xe
        pc = np.load(pc_path)
        px, pm = np.load(PDIR / f"o{o}_all.npy"), np.load(PDIR / f"o{o}_mlpXall.npy")
        gt = gt_from_df(split_per_user(train_df, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        grp = "주" if o in (42, 1, 2) else "독립"
        r = res.setdefault(grp, {"den": np.zeros(len(B1))})
        r["den"] += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        r["cat 단독"] = r.get("cat 단독", 0) + hits(u, i, pc, gt1, B1)
        for wm, wc in grid:
            k = f"{wm:g}_{wc:g}"
            r[k] = r.get(k, 0) + hits(u, i, (1 - wm - wc) * px + wm * pm + wc * pc, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t:.0f}s)")
    tot = {k: res["주"][k] + res["독립"][k] for k in res["주"]}
    half = np.random.default_rng(11).random(len(B1)) < 0.5
    for grp, r in list(res.items()) + [("fold 6개", tot)]:
        den = r["den"]
        T = pd.DataFrame([{"신경망": wm, "CatBoost": wc, "R@20": r[f"{wm:g}_{wc:g}"].sum() / den.sum()} for wm, wc in grid])
        log(f"== [{grp}] CatBoost 단독 {r['cat 단독'].sum() / den.sum():.5f}\n" + T.pivot(index="신경망", columns="CatBoost", values="R@20").round(5).to_string())
        base = r["0.4_0"]
        keys = [f"{wm:g}_{wc:g}" for wm, wc in grid]
        pick = {nm: max(keys, key=lambda k: r[k][mm].sum() / den[mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
        hc = np.where(half, r[pick["뒤"]], r[pick["앞"]])
        paired(f"[{grp}] 3자 교차 선택 {pick} − V10 구성(신경망 0.4, CatBoost 0)", hc, base, den)
        for wc in (0.1, 0.2, 0.3):
            avg_c = sum(r[f"{wm:g}_{wc:g}"] for wm in (0.2, 0.3, 0.4) if wm + wc <= 0.8) / 3
            avg_b = sum(r[f"{wm:g}_0"] for wm in (0.2, 0.3, 0.4)) / 3
            paired(f"[{grp}] CatBoost {wc:g} (신경망 0.2~0.4 평균) − CatBoost 0 (같은 범위)", avg_c, avg_b, den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
