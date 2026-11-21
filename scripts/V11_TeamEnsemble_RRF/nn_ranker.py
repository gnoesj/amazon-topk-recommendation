"""[V7] GPU 신경망 랭커 (MLP) — 담당: kwonyeonghun (권영훈)

XGBoost·CatBoost와 같은 98개 feature, 같은 목적(후보가 정답인가: 이진 분류, 로그 손실)이라 출력이 같은 척도의 확률입니다.
그래서 V2~V6의 제출 방식(분위 매핑 Q + 서브샘플 평균 P, 후보가 아니면 0점)에 그대로 섞을 수 있습니다.
트리 모델은 feature를 구간으로 잘라 계단 모양 함수를 만들고, 신경망은 feature를 연속적으로 섞는 매끄러운 함수를 만듭니다.
같은 feature에서 서로 다른 오류를 낼 것으로 기대하고 섞습니다 (Krogh & Vedelsby, 1995: 앙상블 이득 = 모델 간 불일치).

전처리 (트리와 달리 신경망은 값의 크기·꼬리에 민감)
  feature별 분위 변환: 학습 표본의 분위수(1001개)로 값 → [0, 1] 순위 → 표준정규 값. 극단값·긴 꼬리를 정리하고 단조성은 유지
  결측(가격 2개·출시일 1개 열): 0(중앙)으로 채우고, 결측 표시 열을 추가
"""
import time

import numpy as np
import torch
from scipy.special import ndtri
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NN_PARAMS = dict(hidden=(512, 256, 128), dropout=0.1, lr=1e-3, weight_decay=1e-5, batch=8192, max_epochs=12, patience=2)


class Prep:
    """feature별 분위 변환 + 결측 표시. fit은 학습 표본으로, transform은 학습·검증·제출 모두 같은 기준으로."""

    def fit(self, X, n_knots=1001):
        X = np.where(np.isfinite(X), X, np.nan)
        qs = np.linspace(0, 1, n_knots)
        self.knots, self.levels = [], []
        for j in range(X.shape[1]):
            k = np.nanquantile(X[:, j], qs)
            u, inv = np.unique(k, return_inverse=True)
            self.knots.append(u)
            self.levels.append(np.bincount(inv, weights=qs) / np.bincount(inv))  # 같은 값(동점)은 분위의 평균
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
                col = B[:, j]
                Z[:, j] = ndtri(np.clip(np.interp(col, k, lv), 5e-4, 1 - 5e-4)) if len(k) > 1 else 0.0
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


def fit(Xtr, ytr, Xva=None, yva=None, seed=42, epochs=None, log=print, **kw):
    """Xtr: float16 numpy (n, d), ytr: 0/1. Xva가 있으면 에폭마다 검증 로그 손실로 조기 종료(가장 좋은 에폭의 가중치),
    없으면 epochs만큼 학습. 반환: (모델, 사용한 에폭 수)"""
    p = {**NN_PARAMS, **kw}
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.from_numpy(Xtr).to(DEV)
    y = torch.from_numpy(np.asarray(ytr, np.float32)).to(DEV)
    Xv = torch.from_numpy(Xva).to(DEV) if Xva is not None else None
    yv = torch.from_numpy(np.asarray(yva, np.float32)).to(DEV) if Xva is not None else None
    model = MLP(X.shape[1], p["hidden"], p["dropout"]).to(DEV)
    with torch.no_grad():  # 마지막 편향을 정답 비율의 로짓으로 시작 (불균형 데이터에서 초기 학습 안정)
        r = y.mean().clamp(1e-6, 1 - 1e-6)
        model.net[-1].bias.fill_(torch.log(r / (1 - r)).item())
    n_ep = epochs or p["max_epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    steps = n_ep * ((len(X) + p["batch"] - 1) // p["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=p["lr"], total_steps=steps, pct_start=0.1)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    for ep in range(1, n_ep + 1):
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
        if Xv is None:
            continue
        v = _logloss(model, Xv, yv)
        log(f"    에폭 {ep}: 검증 로그 손실 {v:.6f} ({time.time() - t:.0f}s)")
        if v < best - 1e-7:
            best, best_ep, bad = v, ep, 0
            best_state = {k: t_.detach().clone() for k, t_ in model.state_dict().items()}
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    del X, y, Xv, yv
    torch.cuda.empty_cache()
    return model, (best_ep if Xva is not None else n_ep)


def predict(models, Xt, batch=262_144):
    """Xt: Prep.transform 결과(float16 numpy). 모델들의 확률 평균."""
    out = np.zeros(len(Xt), np.float64)
    for m in models:
        m.eval()
        with torch.no_grad():
            for a in range(0, len(Xt), batch):
                xb = torch.from_numpy(Xt[a:a + batch]).to(DEV)
                out[a:a + batch] += torch.sigmoid(m(xb)).double().cpu().numpy()
    return (out / len(models)).astype(np.float32)


def save(model, path):
    torch.save(model.state_dict(), path)


def load(path, d, **kw):
    p = {**NN_PARAMS, **kw}
    m = MLP(d, p["hidden"], p["dropout"]).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV))
    m.eval()
    return m
