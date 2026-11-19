"""실험 21 (최상윤) — DCNv2 랭커를 V9 구성(fold 16개)에 세 번째 모델로. 일반 방법론 (순서 feature는 V9와 같은 기존 5개).

DCNv2 (Wang et al., WWW 2021): 교차층 x_{l+1} = x0 ⊙ (W_l x_l + b_l) + x_l (전체 랭크 W, 3층)로 명시적 feature 교차를,
병렬 심층망(512-256-128, BatchNorm·SiLU·dropout 0.1)으로 암묵적 교차를 학습해 합침. 트리(XGBoost)·일반 MLP와 다른 함수 형태.
입력·학습은 V9 신경망(mlp16)과 같음: 분위 변환(1001 knots → 정규 분위수) + 결측 표시, AdamW·OneCycle, 시드 5개,
A 유저 × fold 16개 오답 20% 표본, A 내부 10% 조기 종료(로그 손실), 확률 보정 r=0.2.
  dcn16  : 98 feature (FREEDOM 없음, mlp16과 같은 입력)
  dcnF16 : 98 + FREEDOM 3
평가: B1 × fold 42·1·2. 단독 Recall@20, 로짓 상관, top-20 겹침, 고유 적중, 혼합(비중 B1 반분 교차 선택):
  V9 = xgbF16 + mlp16 (실험 15 교차 0.08455) vs 3자 = xgbF16 + mlp16 + dcn, 2자 = xgbF16 + dcn.

    python .../sean237333_exp21_dcn.py
"""
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
import sean237333_exp11_v8 as NN  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp15_f16 as X15  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_fold16 import ALL_FOLDS, sub_path  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

sys.modules["__main__"].Prep = NN.Prep
N_CROSS = 3
W_GRID = np.round(np.arange(0, 0.61, 0.1), 2)


class DCN(nn.Module):
    """NN.MLP와 같은 생성자(d, hidden, dropout) — NN.fit·load_models를 그대로 쓰기 위해. 마지막 층은 self.net[-1]."""

    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.cross = nn.ModuleList([nn.Linear(d, d) for _ in range(N_CROSS)])
        layers, prev = [], d
        for w in hidden:
            layers += [nn.Linear(prev, w), nn.BatchNorm1d(w), nn.SiLU(), nn.Dropout(dropout)]
            prev = w
        self.deep = nn.Sequential(*layers)
        self.net = nn.Sequential(nn.Linear(d + prev, 1))

    def forward(self, x):
        x0 = x.float()
        xl = x0
        for W in self.cross:
            xl = x0 * W(xl) + xl
        return self.net(torch.cat([xl, self.deep(x0)], 1)).squeeze(1)


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def top_sets(u, i, p):
    return {k: set(v) for k, v in R.top_k(u, i, p).items()}


def main() -> None:
    t0 = time.time()
    NN.MLP = DCN                                   # NN.fit·NN.load_models가 DCN을 만들도록
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    val_users = np.random.default_rng(X15.VAL_SEED).choice(np.sort(A), len(A) // 10, replace=False)
    paths = [sub_path(o, 0) for o in ALL_FOLDS]
    feats0 = R.feats_of(pd.read_pickle(paths[0]).iloc[:5].drop(columns=E14.NEW), "raw")
    featsF = feats0 + E14.NEW
    D16 = X15.train_mlp("dcn16", paths, feats0, val_users)
    DF16 = X15.train_mlp("dcnF16", paths, featsF, val_users)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")

    train = load_train()
    H, den = {}, np.zeros(len(B1))
    diag = {"corr": {}, "overlap": {}, "uniq": {}}
    for o in (42, 1, 2):
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        FB = E14.add_feats(FB, E14.fold_embed(o, train, None, None))
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        den += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        P = {"xgbF16": np.load(X15.MDIR / f"predB1_o{o}_xgbF16.npy"), "mlp16": np.load(X15.MDIR / f"predB1_o{o}_mlp16.npy")}
        for nm, (prep, ms), fs in (("dcn16", D16, feats0), ("dcnF16", DF16, featsF)):
            P[nm] = X15.calibrate(NN.predict(ms, prep.transform(FB[fs].to_numpy(np.float32))))
            np.save(X15.MDIR / f"predB1_o{o}_{nm}.npy", P[nm])
        assert all(len(v) == len(FB) for v in P.values())
        # 진단: 로짓 상관, top-20 겹침, 고유 적중 (다른 모델 top-20에는 없는 적중)
        L = {k: logit(v) for k, v in P.items()}
        tops = {k: top_sets(u, i, v) for k, v in P.items()}
        for a, b in (("dcn16", "xgbF16"), ("dcn16", "mlp16"), ("dcnF16", "xgbF16"), ("dcnF16", "mlp16"), ("mlp16", "xgbF16")):
            diag["corr"].setdefault((a, b), []).append(np.corrcoef(L[a], L[b])[0, 1])
            diag["overlap"].setdefault((a, b), []).append(np.mean([len(tops[a].get(int(x), set()) & tops[b].get(int(x), set())) for x in B1]) / K)
        for a in ("dcn16", "dcnF16", "mlp16"):
            others = [k for k in ("xgbF16", "mlp16") if k != a]
            n = sum(len((tops[a].get(int(x), set()) - set().union(*[tops[k].get(int(x), set()) for k in others])) & gt1[x]) for x in B1)
            diag["uniq"][a] = diag["uniq"].get(a, 0) + n
        C = dict(P)
        for m in X15.GRID:
            C[f"V9 {m:g}"] = (1 - m) * P["xgbF16"] + m * P["mlp16"]
        for dn in ("dcn16", "dcnF16"):
            for wm, wd in product(W_GRID, W_GRID):
                if wm + wd <= 0.8:
                    C[f"3자{dn} {wm:g}_{wd:g}"] = (1 - wm - wd) * P["xgbF16"] + wm * P["mlp16"] + wd * P[dn]
        for k, v in C.items():
            H[k] = H.get(k, 0) + hits(u, i, v, gt1, B1)
        log(f"  fold {o} 완료 ({time.time() - t0:.0f}s)")
        del FB
    rc = {k: h.sum() / den.sum() for k, h in H.items()}
    log("== 단독 Recall@20: " + ", ".join(f"{k} {rc[k]:.5f}" for k in ("xgbF16", "mlp16", "dcn16", "dcnF16")))
    log("== 로짓 상관 / top-20 겹침 (fold 평균): " + "; ".join(
        f"{a}–{b} {np.mean(diag['corr'][(a, b)]):.3f} / {np.mean(diag['overlap'][(a, b)]):.3f}" for a, b in diag["corr"]))
    log("== 고유 적중 (자기 top-20에만 있는 정답, fold 3개 합): " + ", ".join(f"{k} {v:,}" for k, v in diag["uniq"].items()))
    half = np.random.default_rng(11).random(len(B1)) < 0.5

    def cross(prefix):
        keys = [k for k in H if k.startswith(prefix)]
        pick = {nm: max(keys, key=lambda k: H[k][mm].sum() / den[mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
        h = np.where(half, H[pick["뒤"]], H[pick["앞"]])
        log(f"  {prefix} 교차 선택: 앞 {pick['앞']}, 뒤 {pick['뒤']} → {h.sum() / den.sum():.5f}")
        return h

    hv9 = cross("V9 ")
    z = np.load(OUTPUT_DIR / "sean237333_hits3f_exp15.npz")
    assert np.array_equal(z["B1"], B1)
    if not np.allclose(hv9, z["cv_xgbF16pmlp16"]):
        log("  주의: V9 교차 선택 결과가 실험 15 저장값과 다름 (예측 파일 확인 필요)")
    for dn in ("dcn16", "dcnF16"):
        best = max((k for k in H if k.startswith(f"3자{dn} ")), key=lambda k: rc[k])
        log(f"  3자 {dn} 최고(참고, 선택 편향 있음): {best} {rc[best]:.5f}")
        h3 = cross(f"3자{dn} ")
        paired(f"3자(xgbF16 + mlp16 + {dn}) 교차 − V9(xgbF16 + mlp16) 교차", h3, hv9, den)
    np.savez(OUTPUT_DIR / "sean237333_hits3f_exp21.npz", B1=B1, den=den,
             **{k.replace(" ", "_").replace("+", "p"): v for k, v in H.items() if not k.startswith("3자")})
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
