"""실험 8 (최상윤) — 누수 없는 V6 기준점(XGBoost 0.7 + CatBoost 0.3)과 MLP 랭커 앙상블.

원칙
- 학습: A 유저(fold 42·1·2)만. 학습 횟수·조기 종료는 A 유저 안에서 떼어 둔 검증 유저(10%)로만 정한다.
  정한 횟수로 A 유저 전체에 다시 학습한 모델을 평가에 쓴다. B 유저 정답은 학습·모델 선택에 쓰지 않는다.
- 평가: B1 유저(개발용). B2는 최종 확인용으로 보존.
- XGBoost: 기존 sean237333_V6_xgb_raw_A (1,800 rounds 고정, 시드 42·43·44).
- CatBoost: V6와 같은 설정(깊이 8 대칭 트리, lr 0.06, GPU), 시드 42·43.
- MLP: 98 feature → 256 → 128 → 64 → 1, BCE(클래스 가중치 없음). 전처리는 학습 데이터 기준
  (큰 값 feature는 부호 유지 log1p → 표준화 → ±5 clip, 결측은 0 + 결측 표시 feature).
- 앙상블 비중은 B1을 둘로 나눠 교차 선택 (각 유저는 자기 정답으로 고르지 않은 비중의 예측으로 평가).

    python .../sean237333_exp8_mlp.py cat     # CatBoost 학습
    python .../sean237333_exp8_mlp.py mlp     # MLP 학습
    python .../sean237333_exp8_mlp.py eval    # B1 평가·진단
    (--noord: 순서 feature를 뺀 조건 전체를 따로 수행)
"""
import argparse
import json
import shutil
import tempfile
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
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import ROUNDS, hits, setup, split_b, train_parts_frame, user_rank, xgb_models  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402

VAL_FRAC = 0.1
VAL_SEED = 2027
CAT_SEEDS = (42, 43)
MLP_SEEDS = (42, 43)
CAT_PARAMS = dict(loss_function="Logloss", eval_metric="Logloss", learning_rate=0.06, depth=8, l2_leaf_reg=10,
                  border_count=254, task_type="GPU", devices="0", thread_count=12, verbose=500,
                  allow_writing_files=False)  # CatBoost는 한글 경로에 쓰지 못함 → 로그 파일 끔
ASCII_TMP = Path(tempfile.gettempdir()) / "sean237333_cat"  # 모델 저장·로드는 ASCII 경로를 거쳐 복사
CAT_MAX_ITERS, CAT_OD_WAIT = 6000, 150
MLP_HIDDEN = (256, 128, 64)
MLP_BATCH, MLP_LR, MLP_MAX_EPOCHS, MLP_DROPOUT = 8192, 1e-3, 12, 0.1
MLP_EVALS_PER_EPOCH, MLP_PATIENCE = 2, 3
LOG_THRESHOLD = 50.0  # |값|이 이보다 커지는 feature는 부호 유지 log1p
CLIP = 5.0
V6_CAT = 0.3
MLP_WEIGHTS = (0.05, 0.1, 0.2, 0.3)


def feats_for(F, noord):
    feats = R.feats_of(F.iloc[:5], "raw")
    return [c for c in feats if "ord_" not in c] if noord else feats


def tag(name, noord):
    return f"{name}_noord" if noord else name


def load_train(noord):
    """A 유저 학습 프레임 → (X, y, user, feats). 검증 유저 마스크도 함께."""
    A, gt, usB, den, parts, evalB = setup()
    F = train_parts_frame(parts, eval_users=usB)
    feats = feats_for(F, noord)
    users = np.unique(F["user_id"].to_numpy())
    val_users = np.random.default_rng(VAL_SEED).choice(users, int(len(users) * VAL_FRAC), replace=False)
    is_val = np.isin(F["user_id"].to_numpy(), val_users)
    X, y = F[feats].to_numpy(np.float32), F["y"].to_numpy(np.float32)
    u = F["user_id"].to_numpy()
    del F
    log(f"학습 {len(y):,}행 (A 유저 {len(users):,}명, 그중 검증 {len(val_users):,}명 {is_val.sum():,}행) | feature {len(feats)}개")
    return X, y, u, is_val, feats


# ---------------- CatBoost ----------------
def train_cat(noord):
    from catboost import CatBoostClassifier, Pool

    mdir = OUTPUT_DIR / f"sean237333_V6_{tag('cat_A', noord)}"
    mdir.mkdir(exist_ok=True)
    X, y, _, is_val, feats = load_train(noord)
    meta = {}
    for s in CAT_SEEDS:
        q = mdir / f"seed{s}.cbm"
        if q.exists():
            continue
        t = time.time()
        m = CatBoostClassifier(**CAT_PARAMS, iterations=CAT_MAX_ITERS, od_type="Iter", od_wait=CAT_OD_WAIT,
                               use_best_model=True, random_seed=s)
        m.fit(Pool(X[~is_val], y[~is_val]), eval_set=Pool(X[is_val], y[is_val]))
        n = m.tree_count_
        log(f"  [cat] seed {s}: A 내부 검증으로 트리 {n}개 선택 ({time.time() - t:.0f}s)")
        del m
        t = time.time()
        m = CatBoostClassifier(**CAT_PARAMS, iterations=n, random_seed=s)
        m.fit(Pool(X, y))
        ASCII_TMP.mkdir(exist_ok=True)
        tmp = ASCII_TMP / q.name
        m.save_model(str(tmp))
        shutil.copy(tmp, q)
        meta[s] = n
        log(f"  [cat] seed {s}: A 전체 재학습 ({time.time() - t:.0f}s)")
    (mdir / "meta.json").write_text(json.dumps({"feats": feats, "trees": meta}), encoding="utf-8")


def cat_models(noord):
    from catboost import CatBoostClassifier

    mdir = OUTPUT_DIR / f"sean237333_V6_{tag('cat_A', noord)}"
    out = []
    for s in CAT_SEEDS:
        m = CatBoostClassifier()
        ASCII_TMP.mkdir(exist_ok=True)
        tmp = ASCII_TMP / f"load_seed{s}.cbm"
        shutil.copy(mdir / f"seed{s}.cbm", tmp)
        m.load_model(str(tmp))
        out.append(m)
    return out


# ---------------- MLP ----------------
class Prep:
    """학습 데이터 기준 전처리 (평가 데이터에는 같은 값 그대로 적용)."""

    def __init__(self, X):
        rng = np.random.default_rng(0)
        S = X[rng.choice(len(X), min(len(X), 2_000_000), replace=False)]
        self.nan_cols = np.flatnonzero(np.isnan(S).any(axis=0))
        self.log_cols = np.flatnonzero(np.nanmax(np.abs(S), axis=0) > LOG_THRESHOLD)
        T = self._log(S.copy())
        self.mean = np.nanmean(T, axis=0)
        self.std = np.nanstd(T, axis=0) + 1e-6

    def _log(self, X):
        X[:, self.log_cols] = np.sign(X[:, self.log_cols]) * np.log1p(np.abs(X[:, self.log_cols]))
        return X

    def __call__(self, X, chunk=1_000_000):
        out = np.empty((len(X), X.shape[1] + len(self.nan_cols)), np.float32)
        for a in range(0, len(X), chunk):
            xb = X[a:a + chunk]
            miss = np.isnan(xb[:, self.nan_cols]).astype(np.float32)
            Z = (self._log(xb.copy()) - self.mean) / self.std
            out[a:a + chunk, :X.shape[1]] = np.clip(np.nan_to_num(Z, nan=0.0), -CLIP, CLIP)
            out[a:a + chunk, X.shape[1]:] = miss
        return out


def build_mlp(n_in):
    import torch.nn as nn

    layers, d = [], n_in
    for h in MLP_HIDDEN:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(MLP_DROPOUT)]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def _fit_mlp(Xt, yt, seed, max_steps=None, Xv=None, yv=None):
    """max_steps를 주면 그만큼만 학습. 아니면 검증 logloss로 조기 종료하고 최적 step 수를 돌려준다."""
    import torch

    torch.manual_seed(seed)
    dev = "cuda"
    net = build_mlp(Xt.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR)
    lossf = torch.nn.BCEWithLogitsLoss()
    n = len(Xt)
    steps_per_epoch = (n + MLP_BATCH - 1) // MLP_BATCH
    eval_every = steps_per_epoch // MLP_EVALS_PER_EPOCH
    total = max_steps or steps_per_epoch * MLP_MAX_EPOCHS
    g = torch.Generator(device=dev).manual_seed(seed)
    best, best_step, best_state, bad, step = np.inf, 0, None, 0, 0
    perm = None
    while step < total:
        if step % steps_per_epoch == 0:
            perm = torch.randperm(n, device=dev, generator=g)
        k = step % steps_per_epoch
        idx = perm[k * MLP_BATCH:(k + 1) * MLP_BATCH]
        net.train()
        opt.zero_grad()
        loss = lossf(net(Xt[idx]).squeeze(1), yt[idx])
        loss.backward()
        opt.step()
        step += 1
        if Xv is not None and step % eval_every == 0:
            vl = float(lossf(predict_mlp(net, Xv, raw=True), yv))
            log(f"    [mlp s{seed}] step {step} (epoch {step / steps_per_epoch:.1f}) val logloss {vl:.6f}")
            if vl < best - 1e-6:
                best, best_step, bad = vl, step, 0
                best_state = {k_: v.detach().clone() for k_, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= MLP_PATIENCE:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_step


def predict_mlp(net, X, raw=False, chunk=1_000_000):
    import torch

    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            xb = X[i:i + chunk]
            if not torch.is_tensor(xb):
                xb = torch.from_numpy(xb).cuda()
            out.append(net(xb).squeeze(1))
    z = torch.cat(out)
    return z if raw else torch.sigmoid(z).float().cpu().numpy()


def train_mlp(noord):
    import pickle

    import torch

    mdir = OUTPUT_DIR / f"sean237333_V6_{tag('mlp_A', noord)}"
    mdir.mkdir(exist_ok=True)
    X, y, _, is_val, feats = load_train(noord)
    prep = Prep(X[~is_val])
    with open(mdir / "prep.pkl", "wb") as f:
        pickle.dump({"prep": prep, "feats": feats}, f)
    Z = torch.from_numpy(prep(X)).cuda()
    del X
    yt = torch.from_numpy(y).cuda()
    vt = torch.from_numpy(is_val).cuda()
    meta = {}
    for s in MLP_SEEDS:
        q = mdir / f"seed{s}.pt"
        if q.exists():
            continue
        t = time.time()
        _, n = _fit_mlp(Z[~vt], yt[~vt], s, Xv=Z[vt], yv=yt[vt])
        log(f"  [mlp] seed {s}: A 내부 검증으로 {n} step 선택 ({time.time() - t:.0f}s)")
        t = time.time()
        net, _ = _fit_mlp(Z, yt, s, max_steps=n)
        torch.save(net.state_dict(), q)
        meta[s] = n
        log(f"  [mlp] seed {s}: A 전체 재학습 ({time.time() - t:.0f}s)")
    (mdir / "meta.json").write_text(json.dumps({"steps": meta, "n_in": int(Z.shape[1])}), encoding="utf-8")


def mlp_predict_frame(FB, noord):
    import pickle

    import torch

    mdir = OUTPUT_DIR / f"sean237333_V6_{tag('mlp_A', noord)}"
    with open(mdir / "prep.pkl", "rb") as f:
        d = pickle.load(f)
    Z = torch.from_numpy(d["prep"](FB[d["feats"]].to_numpy(np.float32))).cuda()
    preds = []
    for s in MLP_SEEDS:
        net = build_mlp(Z.shape[1]).cuda()
        net.load_state_dict(torch.load(mdir / f"seed{s}.pt"))
        preds.append(predict_mlp(net, Z))
    return preds


# ---------------- 평가 ----------------
def rank_score(u, s):
    r = user_rank(u, s)
    n = pd.Series(u).map(pd.Series(u).value_counts()).to_numpy()
    return (1.0 - (r - 1) / np.maximum(n, 1)).astype(np.float32)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def topk_sets(u, i, s):
    return R.top_k(u, i, s)


def overlap(ta, tb, users):
    return float(np.mean([len(set(ta.get(int(x), [])) & set(tb.get(int(x), []))) for x in users]))


def diagnostics(u, i, preds, gt, users, den):
    """상관, top-20 겹침, 모델별 고유 적중, 20위 근처 차이."""
    names = list(preds)
    tops = {k: topk_sets(u, i, p) for k, p in preds.items()}
    log("== 다양성 (로짓 상관 / 유저당 top-20 겹침)")
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            x, z = names[a], names[b]
            c = np.corrcoef(logit(preds[x]), logit(preds[z]))[0, 1]
            log(f"  {x:>8s} vs {z:<8s} 로짓 상관 {c:.4f} | top-20 겹침 {overlap(tops[x], tops[z], users):.2f}/20")
    hitset = {k: {(int(x), it) for x in users for it in set(tops[k].get(int(x), [])) & gt[x]} for k in names}
    log("== 고유 적중 (그 모델 top-20에는 있고 다른 모델 top-20에는 없는 정답 수)")
    for a in names:
        for b in names:
            if a != b:
                log(f"  {a} 적중 − {b} 적중: {len(hitset[a] - hitset[b]):,}개  ({b} 전체 적중 {len(hitset[b]):,}개)")
    return tops, hitset


def near_top(u, i, base, other, gt, users, label):
    """기준(base)에서 21~40위였던 정답 중 other가 top-20에 넣은 수, 기준 11~20위 정답 중 other가 20위 밖으로 뺀 수."""
    rb, ro = user_rank(u, base), user_rank(u, other)
    key = pd.Series(u).astype(np.int64) * 100000 + pd.Series(i).astype(np.int64)
    gtk = {int(x) * 100000 + int(it) for x in users for it in gt[x]}
    isgt = key.isin(gtk).to_numpy()
    up = isgt & (rb > 20) & (rb <= 40)
    down = isgt & (rb > 10) & (rb <= 20)
    log(f"  [{label}] 기준 21~40위 정답 {up.sum():,}개 중 top-20 진입 {(ro[up] <= 20).sum():,}개 | "
        f"기준 11~20위 정답 {down.sum():,}개 중 20위 밖 이탈 {(ro[down] > 20).sum():,}개")


def blends(preds, ranks, m):
    """V6 비율(xgb 0.7 : cat 0.3)을 유지하고 MLP 비중 m을 더한다."""
    wx, wc = (1 - V6_CAT) * (1 - m), V6_CAT * (1 - m)
    return {
        f"prob m={m}": wx * preds["xgb"] + wc * preds["cat"] + m * preds["mlp"],
        f"rank m={m}": wx * ranks["xgb"] + wc * ranks["cat"] + m * ranks["mlp"],
    }


def evaluate(noord):
    t0 = time.time()
    A, gt, usB, den, parts, evalB = setup()
    B1, _ = split_b(usB)
    FB = R.load(evalB)
    FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
    gt1 = {u_: gt[u_] for u_ in B1}
    den1 = np.array([min(len(gt1[u_]), K) for u_ in B1], np.float64)
    u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
    feats = feats_for(FB, noord)

    cache = OUTPUT_DIR / f"sean237333_V6_{tag('predB1', noord)}.npz"
    if cache.exists():
        z = np.load(cache)
        seeds_pred = {k: [z[f"{k}{j}"] for j in range(n)] for k, n in (("xgb", 3), ("cat", 2), ("mlp", 2))}
    else:
        xtag = "xgb_noord" if noord else "xgb_raw_A"
        assert all((OUTPUT_DIR / f"sean237333_V6_{xtag}" / f"seed{s}.json").exists() for s in (42, 43, 44)), \
            f"{xtag} 모델이 없음 (A 유저 학습 모델 필요)"
        seeds_pred = {"xgb": [R.predict(m, FB, feats, ROUNDS) for m in xgb_models(None, feats, xtag)]}
        Xc = FB[feats].to_numpy(np.float32)
        seeds_pred["cat"] = [m.predict_proba(Xc)[:, 1].astype(np.float32) for m in cat_models(noord)]
        del Xc
        seeds_pred["mlp"] = mlp_predict_frame(FB, noord)
        np.savez(cache, **{f"{k}{j}": p for k, v in seeds_pred.items() for j, p in enumerate(v)})
    log(f"준비 {time.time() - t0:.0f}s | B1 {len(B1):,}명, {len(FB):,}행, feature {len(feats)}개"
        + (" (순서 feature 제외)" if noord else ""))

    preds = {k: np.mean(v, axis=0).astype(np.float32) for k, v in seeds_pred.items()}
    log("== 단독 (B1)")
    single = {}
    for k, v in seeds_pred.items():
        per = [hits(u, i, p, gt1, B1).sum() / den1.sum() for p in v]
        single[k] = hits(u, i, preds[k], gt1, B1)
        log(f"  {k}: 시드별 " + " / ".join(f"{x:.5f}" for x in per) + f" | 시드 평균 예측 {single[k].sum() / den1.sum():.5f}")

    ranks = {k: rank_score(u, p) for k, p in preds.items()}
    v6 = (1 - V6_CAT) * preds["xgb"] + V6_CAT * preds["cat"]
    h_v6 = hits(u, i, v6, gt1, B1)
    log(f"== V6 기준점 (xgb 0.7 + cat 0.3, 확률 평균): {h_v6.sum() / den1.sum():.5f}")
    h_v6r = hits(u, i, (1 - V6_CAT) * ranks["xgb"] + V6_CAT * ranks["cat"], gt1, B1)
    log(f"   (참고) 같은 비율 순위 결합: {h_v6r.sum() / den1.sum():.5f}")
    paired("V6 − xgb 단독", h_v6, single["xgb"], den1)
    paired("V6 − cat 단독", h_v6, single["cat"], den1)

    diagnostics(u, i, {"xgb": preds["xgb"], "cat": preds["cat"], "mlp": preds["mlp"], "V6": v6}, gt1, B1, den1)
    near_top(u, i, v6, preds["mlp"], gt1, B1, "V6 기준 → MLP 단독")

    log("== V6 + MLP (고정 비중, B1 전체; 참고용 — 공식 수치는 아래 교차 선택)")
    cfg_hits = {}
    for m in MLP_WEIGHTS:
        for name, s in blends(preds, ranks, m).items():
            cfg_hits[name] = hits(u, i, s, gt1, B1)
            log(f"  {name:12s} {cfg_hits[name].sum() / den1.sum():.5f}  ({(cfg_hits[name].sum() / h_v6.sum() - 1) * 100:+.2f}%)")

    # 교차 선택: B1을 두 그룹으로 나눠, 각 그룹 유저는 다른 그룹에서 고른 설정의 예측으로 평가
    grp = np.random.default_rng(11).integers(0, 2, len(B1))
    h_cross = np.zeros(len(B1))
    chosen = []
    for gsel in (0, 1):
        other = grp != gsel
        best = max(cfg_hits, key=lambda c: (cfg_hits[c][other].sum() - h_v6[other].sum()) / den1[other].sum())
        chosen.append(best)
        h_cross[grp == gsel] = cfg_hits[best][grp == gsel]
    log(f"== 교차 선택: 그룹0은 {chosen[0]}, 그룹1은 {chosen[1]} (각각 다른 그룹에서 선택) → {h_cross.sum() / den1.sum():.5f}")
    paired("교차 선택 V6+MLP − V6 (공식)", h_cross, h_v6, den1)

    best_all = max(cfg_hits, key=lambda c: cfg_hits[c].sum())
    s_best = blends(preds, ranks, float(best_all.split("=")[1]))[best_all]
    near_top(u, i, v6, s_best, gt1, B1, f"V6 → {best_all}")
    np.savez(OUTPUT_DIR / f"sean237333_hitsB1_{tag('exp8', noord)}.npz", B1=B1, den=den1, v6=h_v6, cross=h_cross,
             **{k: v for k, v in single.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cat", "mlp", "eval"])
    ap.add_argument("--noord", action="store_true")
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    {"cat": train_cat, "mlp": train_mlp, "eval": evaluate}[args.mode](args.noord)



# ---------------- 3-fold 평가 (B1 유저, fold 42·1·2의 서로 다른 숨긴 정답) ----------------
EVAL_FOLDS = (42, 1, 2)
MLP_WEIGHTS_WIDE = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def fold_preds(o, B1, A, noord):
    """fold o의 B 절반 프레임에서 B1 유저 예측 (모델은 모두 A 유저로만 학습)."""
    from src.data import load_train as load_raw
    from src.metrics import gt_from_df
    from src.split import split_per_user

    cache = OUTPUT_DIR / f"sean237333_V6_{tag('predB1', noord)}_o{o}.npz"
    FB = R.load(R.halves(o, None, A)[1])
    FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
    feats = feats_for(FB, noord)
    if cache.exists():
        z = np.load(cache)
        sp = {k: [z[f"{k}{j}"] for j in range(n)] for k, n in (("xgb", 3), ("cat", 2), ("mlp", 2))}
    else:
        xtag = "xgb_noord" if noord else "xgb_raw_A"
        sp = {"xgb": [R.predict(m, FB, feats, ROUNDS) for m in xgb_models(None, feats, xtag)]}
        Xc = FB[feats].to_numpy(np.float32)
        sp["cat"] = [m.predict_proba(Xc)[:, 1].astype(np.float32) for m in cat_models(noord)]
        del Xc
        sp["mlp"] = mlp_predict_frame(FB, noord)
        np.savez(cache, **{f"{k}{j}": p for k, v in sp.items() for j, p in enumerate(v)})
    gt = gt_from_df(split_per_user(load_raw(), seed=o)[1])
    u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
    return u, i, {k: np.mean(v, axis=0).astype(np.float32) for k, v in sp.items()}, sp, gt


def evaluate3(noord):
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    configs = {}  # name -> 유저별 hit 합 (3 fold)
    den = np.zeros(len(B1))
    per_fold = {}
    for o in EVAL_FOLDS:
        u, i, p, sp, gt = fold_preds(o, B1, A, noord)
        gt1 = {x: gt.get(x, set()) for x in B1}
        d = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        den += d
        rk = {k: rank_score(u, v) for k, v in p.items()}
        sc = {"xgb": p["xgb"], "cat": p["cat"], "mlp": p["mlp"],
              "V6 prob": 0.7 * p["xgb"] + 0.3 * p["cat"], "V6 rank": 0.7 * rk["xgb"] + 0.3 * rk["cat"],
              "xgb+mlp prob m=0.3": 0.7 * p["xgb"] + 0.3 * p["mlp"]}
        for m in MLP_WEIGHTS_WIDE:
            sc.update(blends(p, rk, m))
        for name, s in sc.items():
            h = hits(u, i, s, gt1, B1)
            configs[name] = configs.get(name, 0) + h
            per_fold.setdefault(name, []).append(h.sum() / d.sum())
        per_fold.setdefault("_seed", []).append(
            {k: [round(hits(u, i, x, gt1, B1).sum() / d.sum(), 5) for x in v] for k, v in sp.items()})
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
    log(f"== 3-fold 결과 (B1 {len(B1):,}명, 정답 합 {den.sum():,.0f}개)" + (" [순서 feature 제외]" if noord else ""))
    for j, o in enumerate(EVAL_FOLDS):
        log(f"  fold {o} 시드별: {per_fold['_seed'][j]}")
    base = configs["V6 prob"]
    for name, h in configs.items():
        log(f"  {name:20s} {h.sum() / den.sum():.5f}  ({(h.sum() / base.sum() - 1) * 100:+.2f}% vs V6) | fold별 "
            + " / ".join(f"{x:.5f}" for x in per_fold[name]))
    paired("V6 − xgb", configs["V6 prob"], configs["xgb"], den)
    paired("xgb+mlp(0.3) − xgb", configs["xgb+mlp prob m=0.3"], configs["xgb"], den)
    cand = [c for c in configs if c.startswith(("prob m=", "rank m="))]
    grp = np.random.default_rng(11).integers(0, 2, len(B1))
    hc = np.zeros(len(B1))
    chosen = []
    for g in (0, 1):
        oth = grp != g
        best = max(cand, key=lambda c: configs[c][oth].sum() / den[oth].sum())
        chosen.append(best)
        hc[grp == g] = configs[best][grp == g]
    log(f"== 교차 선택: 그룹0 {chosen[0]}, 그룹1 {chosen[1]} → {hc.sum() / den.sum():.5f}")
    paired("교차 선택 V6+MLP − V6 (공식)", hc, base, den)
    paired("교차 선택 V6+MLP − xgb", hc, configs["xgb"], den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_{tag('exp8', noord)}.npz", B1=B1, den=den, cross=hc,
             **{k.replace(" ", "_").replace("=", ""): v for k, v in configs.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    import sys as _s
    if len(_s.argv) > 1 and _s.argv[1] == "eval3":
        R.KIND = "xgb"
        R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
        evaluate3("--noord" in _s.argv)
        _s.exit(0)


if __name__ == "__main__":
    main()
