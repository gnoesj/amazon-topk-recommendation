"""실험 23 (최상윤) — 세 번째 시스템: V9 + L3AE-Qwen 후보 + 추가 feature 묶음, V9 조건(fold 16개)에서 직접 검증. 일반 방법론.

데이터: sean237333_sys3_build.py (학습 F16x, 평가용 새 후보 FRl_B). 조건(학습 후 한 번의 평가 패스에서 함께 예측):
  cand      : V9 feature(98 + FREEDOM 3) + l3q 3개 (s_l3q·l3q_rank·l3q_new), 후보 = 기존 + L3AE-Qwen 새 후보
  cand_rev  : + rev 묶음 (리뷰 선호)
  cand_probe: + life·txt·rcf 묶음 (생애 구간·리뷰 본문 신호·평점 조건부 CF)
  all       : 전부
  feat_only : 새 후보 없이(기존 후보만) V9 feature + l3q 점수·순위 + 전부 — 후보 효과와 feature 효과 분리
학습: 실험 15와 같음 (A 유저 × fold 16개, 확률 보정, 조기 종료 A 내부 10%). 신경망은 V9 mlp16을 그대로 적용(혼합용).
평가: B1 × fold 42·1·2 + 독립 3·4·5. 기준 V9 구성. 혼합 비중 B1 반분 교차 선택 + 비중 곡선, 적중 이동.

    python .../sean237333_exp23_sys3.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as FT  # noqa: E402
import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
import sean237333_xfeat as XF  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402
from sean237333_sys3_build import BIT_L3, new_b_path, train_path  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
MDIR = OUTPUT_DIR / "sean237333_V6_exp23"
G = XF.GROUPS
CONDS = {
    "cand": (True, G["l3q"]),
    "cand_rev": (True, G["l3q"] + G["rev"]),
    "cand_probe": (True, G["l3q"] + G["life"] + G["txt"] + G["rcf"]),
    "all": (True, G["l3q"] + G["rev"] + G["life"] + G["txt"] + G["rcf"]),
    "feat_only": (False, G["l3q"][:2] + G["rev"] + G["life"] + G["txt"] + G["rcf"]),
}


def is_new(F):
    return (F["src"].to_numpy().astype(np.int64) & BIT_L3) != 0


class It(xgb.DataIter):
    def __init__(self, feats, use_new, drop, eval_users):
        self.feats, self.use_new, self.drop, self.eval_users, self.i = feats, use_new, drop, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(ALL_FOLDS):
            return 0
        F = pd.read_pickle(train_path(ALL_FOLDS[self.i]))
        uu = F["user_id"].to_numpy()
        assert not np.isin(uu, self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        m = ~np.isin(uu, self.drop) & (True if self.use_new else ~is_new(F))
        F = F[m]
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def train(name, feats, use_new, val_users, usB):
    d = MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    models, dtr, dva = [], None, None
    for sd in (42, 43, 44):
        q = d / f"seed{sd}.json"
        m = xgb.Booster()
        if q.exists():
            m.load_model(q)
            nt = int((d / f"seed{sd}.trees").read_text())
        else:
            if dtr is None:
                t = time.time()
                dtr = xgb.QuantileDMatrix(It(feats, use_new, val_users, usB), max_bin=R.XGB_PARAMS["max_bin"])
                V = pd.read_pickle(train_path(ALL_FOLDS[0]))
                V = V[np.isin(V["user_id"].to_numpy(), val_users) & (True if use_new else ~is_new(V))]
                dva = xgb.QuantileDMatrix(V[feats].to_numpy(np.float32), label=V["y"].to_numpy(np.float32), ref=dtr)
                log(f"  [{name}] 학습 {dtr.num_row():,}행 x {len(feats)}열, 조기 종료용 {len(V):,}행 ({time.time() - t:.0f}s)")
                del V
            t = time.time()
            m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, X15.MAX_ROUNDS, evals=[(dva, "val")],
                          early_stopping_rounds=X15.ES, verbose_eval=False)
            nt = m.best_iteration + 1
            m.save_model(q)
            (d / f"seed{sd}.trees").write_text(str(nt))
            log(f"  [{name}] seed {sd}: 트리 {nt}개 (검증 AUC {m.best_score:.5f}, {time.time() - t:.0f}s)")
        models.append((m, nt))
    del dtr, dva
    imp = pd.Series(models[0][0].get_score(importance_type="gain"))
    imp.index = [feats[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k for k in imp.index]
    rk = {k: j + 1 for j, k in enumerate(imp.sort_values(ascending=False).index)}
    new_f = [f for f in feats if f in sum(G.values(), [])]
    log(f"  [{name}] 새 feature gain 순위: " + ", ".join(f"{f} {rk.get(f, '-')}" for f in new_f) + f" (전체 {len(imp)})")
    return models


def eval_frame(o, A, B1, train_df, st):
    F = pd.read_pickle(R.halves(o, None, A)[1])
    F = F[np.isin(F["user_id"].to_numpy(), B1)]
    N = pd.read_pickle(new_b_path(o))
    N = N[np.isin(N["user_id"].to_numpy(), B1)]
    n_old = len(F)
    F = pd.concat([F, N[F.columns.intersection(N.columns)]], ignore_index=True)
    del N
    F = FT.add_rank_features(F, R.RANKED)
    F = E14.add_feats(F, E14.fold_embed(o, train_df, None, None))
    F = XF.add_xfeats(F, XF.Ctx(split_per_user(train_df, seed=o)[0], st), BIT_L3)
    return F, n_old


def main() -> None:
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    feats0 = R.feats_of(pd.read_pickle(sub_path(42, 0)).iloc[:5].drop(columns=E14.NEW), "raw")
    featsF = feats0 + E14.NEW
    MODELS = {nm: (train(nm, featsF + extra, use_new, val_users, usB), featsF + extra, use_new) for nm, (use_new, extra) in CONDS.items()}
    log(f"학습 완료 ({time.time() - t0:.0f}s)")
    train_df = load_train()
    st = XF.Static()
    mlp = NN.load_models(X15.MDIR / "mlp16")
    base_x = []
    for sd in (42, 43, 44):
        m = xgb.Booster()
        m.load_model(X15.MDIR / "xgbF16" / f"seed{sd}.json")
        base_x.append((m, int((X15.MDIR / "xgbF16" / f"seed{sd}.trees").read_text())))
    res = {}
    for o in (42, 1, 2, 3, 4, 5):
        t = time.time()
        F, n_old = eval_frame(o, A, B1, train_df, st)
        gt = gt_from_df(split_per_user(train_df, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        dd = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
        newm = np.zeros(len(F), bool)
        newm[n_old:] = True
        grp = "주" if o in (42, 1, 2) else "독립"
        r = res.setdefault(grp, {"den": np.zeros(len(B1))})
        r["den"] += dd
        # 기준 V9: 기존 후보만, V9 순위 feature(원본) — 42·1·2는 저장 예측, 3·4·5는 다시 예측
        if o in (42, 1, 2):
            bx, bm = np.load(X15.MDIR / f"predB1_o{o}_xgbF16.npy"), np.load(X15.MDIR / f"predB1_o{o}_mlp16.npy")
        else:
            Fo = R.load(R.halves(o, None, A)[1])
            Fo = E14.add_feats(Fo[np.isin(Fo["user_id"].to_numpy(), B1)].reset_index(drop=True), E14.fold_embed(o, train_df, None, None))
            bx = X15.calibrate(np.mean([R.predict(m, Fo, featsF, nt) for m, nt in base_x], axis=0))
            bm = X15.calibrate(NN.predict(mlp[1], mlp[0].transform(Fo[feats0].to_numpy(np.float32))))
            del Fo
        assert len(bx) == n_old
        for m_ in X15.GRID:
            r[f"V9 {m_:g}"] = r.get(f"V9 {m_:g}", 0) + hits(u[:n_old], i[:n_old], (1 - m_) * bx + m_ * bm, gt1, B1)
        pm_all = X15.calibrate(NN.predict(mlp[1], mlp[0].transform(F[feats0].to_numpy(np.float32))))
        msg = []
        for nm, (ms, fs, use_new) in MODELS.items():
            sel = np.ones(len(F), bool) if use_new else ~newm
            # 새 후보를 안 쓰는 조건은 기존 후보만으로 순위 feature가 달라지므로 원본 순서(앞 n_old행)의 V9 순위 feature를 그대로 씀
            Fs = F if use_new else F.iloc[:n_old]
            px = X15.calibrate(np.mean([R.predict(m, Fs, fs, nt) for m, nt in ms], axis=0))
            pm = pm_all if use_new else bm
            us_, is_ = u[sel], i[sel]
            for m_ in X15.GRID:
                r[f"{nm} {m_:g}"] = r.get(f"{nm} {m_:g}", 0) + hits(us_, is_, (1 - m_) * px + m_ * pm, gt1, B1)
            if use_new:
                rec = R.top_k(us_, is_, 0.6 * px + 0.4 * pm)
                newset = set(zip(u[newm].tolist(), i[newm].tolist()))
                r[f"{nm} 새후보적중"] = r.get(f"{nm} 새후보적중", 0) + sum(sum((int(x), it) in newset for it in set(rec.get(int(x), [])) & gt1[x]) for x in B1)
            msg.append(f"{nm} {r[f'{nm} 0'].sum() / r['den'].sum():.5f}")
        log(f"  fold {o}: 새 후보 {int(newm.sum()) / len(B1):.1f}개/유저 | XGBoost 단독 누적: V9 {r['V9 0'].sum() / r['den'].sum():.5f}, " + ", ".join(msg) + f" ({time.time() - t:.0f}s)")
        del F
    half = np.random.default_rng(11).random(len(B1)) < 0.5

    def cross(r, prefix):
        keys = [f"{prefix} {m:g}" for m in X15.GRID]
        pick = {nm: max(keys, key=lambda k: r[k][mm].sum() / r["den"][mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
        return np.where(half, r[pick["뒤"]], r[pick["앞"]]), pick

    tot = {k: res["주"][k] + res["독립"][k] for k in res["주"] if isinstance(res["주"][k], np.ndarray)}
    for grp, r in list(res.items()) + [("fold 6개", tot)]:
        den = r["den"]
        log(f"== [{grp}] 신경망 비중별 Recall@20")
        for nm in ["V9"] + list(CONDS):
            log(f"  {nm:10s} " + " ".join(f"{m:g}:{r[f'{nm} {m:g}'].sum() / den.sum():.5f}" for m in X15.GRID)
                + f" | 0.1~0.4 평균 {np.mean([r[f'{nm} {m:g}'].sum() for m in (0.1, 0.2, 0.3, 0.4)]) / den.sum():.5f}"
                + (f" | 새 후보 적중(m=0.4) {r.get(f'{nm} 새후보적중', 0)}" if grp != "fold 6개" and f"{nm} 새후보적중" in r else ""))
        hb, _ = cross(r, "V9")
        for nm in CONDS:
            paired(f"[{grp}] XGBoost 단독 {nm} − V9", r[f"{nm} 0"], r["V9 0"], den)
            hn, pk = cross(r, nm)
            paired(f"[{grp}] 혼합 교차 {nm} − V9 (선택 {pk})", hn, hb, den)
            avg_n = sum(r[f"{nm} {m:g}"] for m in (0.1, 0.2, 0.3, 0.4)) / 4
            avg_b = sum(r[f"V9 {m:g}"] for m in (0.1, 0.2, 0.3, 0.4)) / 4
            paired(f"[{grp}] 비중 0.1~0.4 평균 {nm} − V9", avg_n, avg_b, den)
    np.savez(OUTPUT_DIR / "sean237333_hits_exp23.npz", B1=B1,
             **{f"{g}_{k.replace(' ', '_')}": v for g, r in res.items() for k, v in r.items() if isinstance(v, np.ndarray)})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
