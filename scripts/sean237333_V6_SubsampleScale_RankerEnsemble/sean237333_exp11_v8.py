"""실험 11 (최상윤) — V8 랭커 결합: fold 8개 XGBoost + CatBoost + 권영훈 V7 방식 신경망(MLP).

질문: 각각 효과가 확인된 두 변화(학습 fold 8개 XGBoost: 실험 9 / 신경망 혼합: 권영훈 V7, LB 0.08170)를
      함께 쓰면 추가로 오르는가.

신경망: 권영훈 `nn_ranker.py`(kwonyeonghun 브랜치 V7)와 같은 구조·전처리를 이 파일에 옮김
  (분위 변환 입력 + 결측 표시, MLP 512-256-128 BatchNorm·SiLU·Dropout 0.1, AdamW 1e-3, OneCycle, 배치 8192, 시드 5개).
  차이 하나: 조기 종료를 평가 유저가 아니라 A 유저 안에서 떼어 둔 10%(VAL_SEED 2027)의 fold 42 행으로 정함
  (권영훈 로컬 비교는 fold 42 B 유저로 조기 종료 → 평가 유저 정보가 에폭 선택에 들어감). 검증 유저는 학습에서 뺌.
  mlp3 = A 유저 × fold 42·1·2, mlp8 = A 유저 × fold 8개 (42·1·2·3~7).
CatBoost: 실험 8 모델(A 유저 × fold 3개, 시드 2) 예측 캐시 그대로. fold 8개 CatBoost는 메모리 문제로 이번엔 제외.
평가: B1 유저 × fold 42·1·2 B 절반 (실험 8·9와 같음). 혼합 비중은 V6·V7과 같은 값으로 미리 고정
  (XGB 0.7 + Cat 0.3, 그 위에 MLP 0.2). B2 미사용.

    python .../sean237333_exp11_v8.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_FOLDS = (42, 1, 2)
TRAIN_SETS = {"mlp3": (42, 1, 2), "mlp8": (42, 1, 2, 3, 4, 5, 6, 7)}
MLP_SEEDS = (42, 43, 44, 45, 46)
VAL_SEED = 2027
NN_PARAMS = dict(hidden=(512, 256, 128), dropout=0.1, lr=1e-3, weight_decay=1e-5, batch=8192, max_epochs=12, patience=2)
MDIR = OUTPUT_DIR / "sean237333_V6_exp11"


# ── 권영훈 nn_ranker.py와 같은 전처리·모델 ──────────────────────────────
class Prep:
    def fit(self, X, n_knots=1001):
        X = np.where(np.isfinite(X), X, np.nan)
        qs = np.linspace(0, 1, n_knots)
        self.knots, self.levels = [], []
        for j in range(X.shape[1]):
            k = np.nanquantile(X[:, j], qs)
            u, inv = np.unique(k, return_inverse=True)
            self.knots.append(u)
            self.levels.append(np.bincount(inv, weights=qs) / np.bincount(inv))
        self.miss = np.flatnonzero(np.isnan(X).mean(0) > 0)
        return self

    @property
    def dim(self):
        return len(self.knots) + len(self.miss)

    def transform(self, X, chunk=1_000_000):
        out = np.empty((len(X), self.dim), np.float16)
        for a in range(0, len(X), chunk):
            B = np.asarray(X[a:a + chunk], np.float32)
            B = np.where(np.isfinite(B), B, np.nan)
            Z = np.empty(B.shape, np.float32)
            for j, (k, lv) in enumerate(zip(self.knots, self.levels)):
                Z[:, j] = ndtri(np.clip(np.interp(B[:, j], k, lv), 5e-4, 1 - 5e-4)) if len(k) > 1 else 0.0
            nan = np.isnan(B)
            Z[nan] = 0.0
            out[a:a + chunk, :Z.shape[1]] = Z
            out[a:a + chunk, Z.shape[1]:] = nan[:, self.miss]
        return out


class MLP(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        layers, prev = [], d
        for w in hidden:
            layers += [nn.Linear(prev, w), nn.BatchNorm1d(w), nn.SiLU(), nn.Dropout(dropout)]
            prev = w
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.float()).squeeze(1)


def _logloss(model, X, y, batch=262_144):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for a in range(0, len(X), batch):
            tot += nn.functional.binary_cross_entropy_with_logits(model(X[a:a + batch]), y[a:a + batch], reduction="sum").item()
    return tot / len(X)


def fit(Xtr, ytr, Xva, yva, seed):
    p = NN_PARAMS
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(ytr.astype(np.float32)).to(DEV)
    Xv, yv = torch.from_numpy(Xva).to(DEV), torch.from_numpy(yva.astype(np.float32)).to(DEV)
    model = MLP(X.shape[1], p["hidden"], p["dropout"]).to(DEV)
    with torch.no_grad():
        r = y.mean().clamp(1e-6, 1 - 1e-6)
        model.net[-1].bias.fill_(torch.log(r / (1 - r)).item())
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    steps = p["max_epochs"] * ((len(X) + p["batch"] - 1) // p["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=p["lr"], total_steps=steps, pct_start=0.1)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    for ep in range(1, p["max_epochs"] + 1):
        t = time.time()
        model.train()
        perm = torch.randperm(len(X), device=DEV, generator=g)
        for a in range(0, len(X), p["batch"]):
            idx = perm[a:a + p["batch"]]
            loss = nn.functional.binary_cross_entropy_with_logits(model(X[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        v = _logloss(model, Xv, yv)
        log(f"    에폭 {ep}: 검증 로그 손실 {v:.6f} ({time.time() - t:.0f}s)")
        if v < best - 1e-7:
            best, best_ep, bad = v, ep, 0
            best_state = {k: t_.detach().clone() for k, t_ in model.state_dict().items()}
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    model.load_state_dict(best_state)
    del X, y, Xv, yv
    torch.cuda.empty_cache()
    return model, best_ep


def predict(models, Xt, batch=262_144):
    out = np.zeros(len(Xt), np.float64)
    for m in models:
        m.eval()
        with torch.no_grad():
            for a in range(0, len(Xt), batch):
                out[a:a + batch] += torch.sigmoid(m(torch.from_numpy(Xt[a:a + batch]).to(DEV))).double().cpu().numpy()
    return (out / len(models)).astype(np.float32)


# ── 학습 ────────────────────────────────────────────────────────────────
def pos_path(o, A):
    half = R.halves(o, None, A)[0]
    R.load_train_part(half)
    return half.with_name(half.stem + "pos.pkl")


def train_set(name, folds, A, usB, feats):
    d = MDIR / name
    d.mkdir(parents=True, exist_ok=True)
    if all((d / f"s{s}.pt").exists() for s in MLP_SEEDS) and (d / "prep.pkl").exists():
        return d
    rng = np.random.default_rng(VAL_SEED)
    val_users = rng.choice(np.sort(A), len(A) // 10, replace=False)
    paths = [pos_path(o, A) for o in folds]
    t = time.time()
    if (d / "prep.pkl").exists():
        prep = pd.read_pickle(d / "prep.pkl")
    else:
        smp = []
        for q in paths:
            F = pd.read_pickle(q)
            F = F[~np.isin(F["user_id"].to_numpy(), val_users)]
            smp.append(F[feats].sample(min(400_000, len(F)), random_state=0))
            del F
        prep = Prep().fit(pd.concat(smp).to_numpy(np.float32))
        pd.to_pickle(prep, d / "prep.pkl")
        del smp
    Xs, ys, Xv, yv = [], [], None, None
    for o, q in zip(folds, paths):
        F = pd.read_pickle(q)
        uu = F["user_id"].to_numpy()
        assert not np.isin(uu, usB).any(), "평가(B) 유저가 학습 파일에 있음 — 누수"
        mv = np.isin(uu, val_users)
        if o == 42:
            Xv, yv = prep.transform(F.loc[mv, feats].to_numpy(np.float32)), F.loc[mv, "y"].to_numpy(np.int8)
        Xs.append(prep.transform(F.loc[~mv, feats].to_numpy(np.float32)))
        ys.append(F.loc[~mv, "y"].to_numpy(np.int8))
        del F
    Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
    del Xs, ys
    log(f"[{name}] 학습 {len(Xtr):,}행 x {Xtr.shape[1]}열, 조기 종료용(A 내부 검증 유저, fold 42) {len(Xv):,}행 ({time.time() - t:.0f}s)")
    for s in MLP_SEEDS:
        if (d / f"s{s}.pt").exists():
            continue
        t = time.time()
        m, ep = fit(Xtr, ytr, Xv, yv, s)
        torch.save(m.state_dict(), d / f"s{s}.pt")
        (d / f"s{s}.epochs").write_text(str(ep))
        log(f"[{name}] seed {s}: 가장 좋은 에폭 {ep} ({time.time() - t:.0f}s)")
    del Xtr, ytr, Xv, yv
    return d


def load_models(d):
    prep = pd.read_pickle(d / "prep.pkl")
    ms = []
    for s in MLP_SEEDS:
        m = MLP(prep.dim, NN_PARAMS["hidden"], NN_PARAMS["dropout"]).to(DEV)
        m.load_state_dict(torch.load(d / f"s{s}.pt", map_location=DEV))
        ms.append(m.eval())
    return prep, ms


# ── 평가 ────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    feats = R.feats_of(pd.read_pickle(pos_path(42, A)).iloc[:5], "raw")
    dirs = {name: train_set(name, folds, A, usB, feats) for name, folds in TRAIN_SETS.items()}
    train = load_train()
    H, den = {}, np.zeros(len(B1))
    for o in EVAL_FOLDS:
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        P = {}
        for name, d in dirs.items():
            cache = MDIR / f"predB1_o{o}_{name}.npy"
            if not cache.exists():
                prep, ms = load_models(d)
                np.save(cache, predict(ms, prep.transform(FB[feats].to_numpy(np.float32))))
                del ms
            P[name] = np.load(cache)
        z = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}.npz")
        P["xgb3"] = np.mean([z[f"xgb{j}"] for j in range(3)], axis=0)
        P["cat3"] = np.mean([z[f"cat{j}"] for j in range(2)], axis=0)
        P["xgb8"] = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}_exp9_f8.npy")
        assert all(len(v) == len(FB) for v in P.values())
        C = {
            "xgb3": P["xgb3"], "xgb8": P["xgb8"], "cat3": P["cat3"], "mlp3": P["mlp3"], "mlp8": P["mlp8"],
            "V6eq (xgb3·cat3)": 0.7 * P["xgb3"] + 0.3 * P["cat3"],
            "V7eq (xgb3·cat3·mlp3)": 0.8 * (0.7 * P["xgb3"] + 0.3 * P["cat3"]) + 0.2 * P["mlp3"],
            "xgb8·cat3": 0.7 * P["xgb8"] + 0.3 * P["cat3"],
            "xgb8·mlp8": 0.8 * P["xgb8"] + 0.2 * P["mlp8"],
            "V8a (xgb8·cat3·mlp3)": 0.8 * (0.7 * P["xgb8"] + 0.3 * P["cat3"]) + 0.2 * P["mlp3"],
            "V8 (xgb8·cat3·mlp8)": 0.8 * (0.7 * P["xgb8"] + 0.3 * P["cat3"]) + 0.2 * P["mlp8"],
        }
        for m in (0.1, 0.3, 0.4):
            C[f"V8 mlp{m:g}"] = (1 - m) * (0.7 * P["xgb8"] + 0.3 * P["cat3"]) + m * P["mlp8"]
        for k, v in C.items():
            H[k] = H.get(k, 0) + hits(u, i, v, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
        del FB
    log("== B1 × 3 fold (Recall@20)")
    base = H["V7eq (xgb3·cat3·mlp3)"]
    for k, h in H.items():
        log(f"  {k:24s} {h.sum() / den.sum():.5f}  (V7eq 대비 {(h.sum() / base.sum() - 1) * 100:+.2f}%)")
    log("== 짝 비교 (비중은 미리 고정한 값)")
    paired("V8 − V7eq (주 비교)", H["V8 (xgb8·cat3·mlp8)"], base, den)
    paired("V8 − xgb8·cat3 (fold 8개 위에서 신경망 효과)", H["V8 (xgb8·cat3·mlp8)"], H["xgb8·cat3"], den)
    paired("V8 − V8a (신경망 학습 fold 8 vs 3)", H["V8 (xgb8·cat3·mlp8)"], H["V8a (xgb8·cat3·mlp3)"], den)
    paired("V7eq − V6eq (V7 신경망 효과 재현)", base, H["V6eq (xgb3·cat3)"], den)
    paired("xgb8·cat3 − xgb8 (fold 8개 위에서 CatBoost 효과)", H["xgb8·cat3"], H["xgb8"], den)
    paired("V8 − xgb8 (단독 최고 대비)", H["V8 (xgb8·cat3·mlp8)"], H["xgb8"], den)
    np.savez(OUTPUT_DIR / "sean237333_hits3f_exp11.npz", B1=B1, den=den, **{k.replace(" ", "_").replace("·", "-").replace("(", "").replace(")", ""): v
                                                                          for k, v in H.items()})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
