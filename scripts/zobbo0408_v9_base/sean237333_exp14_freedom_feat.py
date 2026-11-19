"""실험 14 (최상윤) — FREEDOM(텍스트+속성 그래프) 점수를 랭커 feature로 추가 (후보는 그대로, fold 재생성 없음).

근거 (실험 12): FREEDOM-text+attr 단독 Recall@50 0.0863 (EASE 0.0766), @200 0.1898 (EASE 0.1487), 기존 후보 밖 새 정답
밀도도 기존 후보 평균의 1.3~1.8배. 후보를 늘리기 전에(디스크·fold 재생성 필요) 먼저 '같은 후보 안에서 순위를 더 잘 매기는가'를 확인.

FREEDOM: 각 fold의 관측 이력(tr) 전체로 학습 (feature 생성기이므로 검증용으로 일부 유저 이력을 떼지 않음 — 떼면 그 유저만
  feature 조건이 달라짐). 에폭은 실험 12의 조기 종료 결과(A 유저 검증, 70~100, 중앙 90)로 90 고정. 시드 0.
새 feature (후보 행마다): fr_s = 유저·상품 점수, fr_rank = 전체 상품 중 순위(이미 본 상품 제외, 1 = 최고),
  fr_rpct = 그 유저의 후보 안에서 순위 비율 (0 = 최고)
랭커: XGBoost, 실험 9와 같은 설정·데이터(A 유저 × fold 8개, 1,800 rounds, 시드 42·43·44) + 새 feature 3개.
평가: B1 × fold 42·1·2. 비교 기준: 실험 9 모델(같은 데이터·설정, 새 feature 없음) — 짝 비교.

    python .../sean237333_exp14_freedom_feat.py [--noord]
  --noord: 순서 feature(ord_cnt1·3·10·30, ord_w30)를 뺀 조건. 같은 조건의 기준 모델(새 feature 없음)도 같은 방식으로 학습해 짝 비교.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
import ranker as R  # noqa: E402
import sean237333_freedom as FR  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import ROUNDS, SEEDS, hits, setup, split_b  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

DEV = "cuda"
TRAIN_FOLDS = (42, 1, 2, 3, 4, 5, 6, 7)
EVAL_FOLDS = (42, 1, 2)
EPOCHS = 90
NEW = ["fr_s", "fr_rank", "fr_rpct"]
EDIR = OUTPUT_DIR / "sean237333_V6_exp14"


def train_freedom(tr, graphs, Et, cond="text+attr", seed=0):
    """FR.train_model과 같은 학습(차수 기반 간선 제거, LightGCN 2층, 상품 그래프, 텍스트 정렬 손실)을 검증 분리 없이 고정 에폭."""
    torch.manual_seed(seed)
    uu = torch.from_numpy(tr["user_id"].to_numpy()).to(DEV)
    ii = torch.from_numpy(tr["item_id"].to_numpy()).to(DEV)
    du = torch.bincount(uu, minlength=N_USERS).float()
    di = torch.bincount(ii, minlength=N_ITEMS).float()
    w = 1 / (du[uu] * di[ii]).sqrt()
    n_keep = int(FR.P["keep"] * len(uu))
    model = FR.Freedom(N_USERS, N_ITEMS, graphs.get(cond), Et, "text" in cond).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=FR.P["lr"])
    for ep in range(EPOCHS):
        model.train()
        keep = torch.multinomial(w, n_keep, replacement=False)
        Adj = FR.ui_adj(uu[keep], ii[keep], N_USERS, N_ITEMS)
        perm = torch.randperm(len(uu), device=DEV)
        for a in range(0, len(perm), FR.P["batch"]):
            b = perm[a:a + FR.P["batch"]]
            bu, bi = uu[b], ii[b]
            bj = torch.randint(0, N_ITEMS, (len(b),), device=DEV)
            U, I = model(Adj)
            pu = U[bu]
            loss = -nn.functional.logsigmoid((pu * I[bi]).sum(1) - (pu * I[bj]).sum(1)).mean()
            if model.proj is not None:
                loss = loss + FR.P["mm_w"] * -nn.functional.logsigmoid(
                    (pu * model.proj(model.feat[bi])).sum(1) - (pu * model.proj(model.feat[bj])).sum(1)).mean()
            reg = (model.Eu.weight[bu].pow(2).sum() + model.Ei.weight[bi].pow(2).sum() + model.Ei.weight[bj].pow(2).sum()) / len(b)
            loss = loss + FR.P["reg"] * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        U, I = model(FR.ui_adj(uu, ii, N_USERS, N_ITEMS))
    return U, I


def fold_embed(o, train, graphs, Et):
    p = EDIR / f"freedom_o{o}.pt"
    if not p.exists():
        t = time.time()
        tr, _ = split_per_user(train, seed=o)
        U, I = train_freedom(tr, graphs, Et)
        seen = tr.groupby("user_id")["item_id"].apply(np.array)
        # 전체 상품 중 순위 계산용: 유저별 점수 분포에서 각 후보의 순위를 빠르게 얻기 위해 유저별 정렬된 점수를 저장
        torch.save({"U": U.half().cpu(), "I": I.half().cpu(),
                    "seen_u": np.repeat(seen.index.to_numpy(), seen.str.len()), "seen_i": np.concatenate(seen.to_numpy())}, p)
        log(f"  FREEDOM fold {o} 학습 ({time.time() - t:.0f}s)")
    return torch.load(p, weights_only=False)


def add_feats(F, emb):
    """F(user_id, item_id 포함)에 NEW feature 3개를 제자리에서 붙여 돌려줌 (큰 표를 복사하지 않으려고)."""
    U, I = emb["U"].to(DEV).float(), emb["I"].to(DEV).float()
    u = torch.from_numpy(F["user_id"].to_numpy().astype(np.int64)).to(DEV)
    i = torch.from_numpy(F["item_id"].to_numpy().astype(np.int64)).to(DEV)
    s = (U[u] * I[i]).sum(1)
    # 전체 상품 중 순위: (점수 > 후보 점수)인 상품 수 + 1, 이미 본 상품 제외. 유저 블록마다 −점수를 오름차순 정렬하고
    # 유저별 후보 점수를 (유저, 후보 위치) 행렬로 펴서 행 단위 searchsorted.
    rank = torch.empty_like(s)
    uniq, inv = torch.unique(u, return_inverse=True)
    inv_np = inv.cpu().numpy()
    pos = torch.from_numpy(pd.Series(inv_np).groupby(inv_np).cumcount().to_numpy()).to(DEV)
    seen = torch.zeros(N_USERS, N_ITEMS, dtype=torch.bool)
    seen[torch.from_numpy(emb["seen_u"].astype(np.int64)), torch.from_numpy(emb["seen_i"].astype(np.int64))] = True
    for a in range(0, len(uniq), 2048):
        ub = uniq[a:a + 2048]
        neg = torch.sort(-(U[ub] @ I.T).masked_fill(seen[ub.cpu()].to(DEV), -torch.inf), dim=1).values
        sel = torch.nonzero((inv >= a) & (inv < a + len(ub))).squeeze(1)
        lu, lp = inv[sel] - a, pos[sel]
        V = torch.full((len(ub), int(lp.max()) + 1), torch.inf, device=DEV)
        V[lu, lp] = -s[sel]
        cnt = torch.searchsorted(neg, V, right=False)          # −S < −s 인 개수 = S > s 인 개수
        rank[sel] = cnt[lu, lp].float() + 1
        del neg, V, cnt
    out = F
    out["fr_s"] = s.cpu().numpy().astype(np.float32)
    out["fr_rank"] = rank.cpu().numpy().astype(np.float32)
    rp = pd.Series(out["fr_s"].to_numpy()).groupby(out["user_id"].to_numpy()).rank(ascending=False, pct=True)
    out["fr_rpct"] = rp.to_numpy().astype(np.float32)
    del U, I
    torch.cuda.empty_cache()
    return out


class PartIterNew(xgb.DataIter):
    def __init__(self, paths, embs, feats, eval_users):
        self.paths, self.embs, self.feats, self.eval_users, self.i = paths, embs, feats, eval_users, 0
        super().__init__(cache_prefix=None)

    def next(self, input_data):
        if self.i == len(self.paths):
            return 0
        F = pd.read_pickle(self.paths[self.i])
        assert not np.isin(F["user_id"].unique(), self.eval_users).any(), "평가 유저가 학습에 포함됨 — 누수"
        F = add_feats(F, self.embs[self.i])
        input_data(data=F[self.feats].to_numpy(np.float32), label=F["y"].to_numpy(np.float32))
        self.i += 1
        return 1

    def reset(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noord", action="store_true")
    args = ap.parse_args()
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if gpu.cuda_ok() else "cpu"
    t0 = time.time()
    EDIR.mkdir(exist_ok=True)
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    train = load_train()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    graphs, Et = FR.item_graphs(M, E_st)
    embs = {o: fold_embed(o, train, graphs, Et) for o in TRAIN_FOLDS}
    del graphs, Et
    torch.cuda.empty_cache()
    paths = []
    for o in TRAIN_FOLDS:
        half = R.halves(o, None, A)[0]
        paths.append(half.with_name(half.stem + "pos.pkl"))
    feats0 = R.feats_of(pd.read_pickle(paths[0]).iloc[:5], "raw")
    if args.noord:
        feats0 = [c for c in feats0 if "ord_" not in c]
    feats = feats0 + NEW
    log(f"  feature {len(feats0)}개 + 새 {len(NEW)}개 (순서 feature {'제외' if args.noord else '포함'})")
    def train_set(sub, fs):
        d = EDIR / sub
        d.mkdir(exist_ok=True)
        models, dtr = [], None
        for sd in SEEDS:
            q = d / f"xgb_seed{sd}.json"
            m = xgb.Booster()
            if q.exists():
                m.load_model(q)
            else:
                if dtr is None:
                    t = time.time()
                    dtr = xgb.QuantileDMatrix(PartIterNew(paths, [embs[o] for o in TRAIN_FOLDS], fs, usB),
                                              max_bin=R.XGB_PARAMS["max_bin"])
                    log(f"  [{sub}] 학습 행렬 {dtr.num_row():,}행 x {len(fs)}열 ({time.time() - t:.0f}s)")
                t = time.time()
                m = xgb.train({**R.XGB_PARAMS, "seed": sd}, dtr, ROUNDS)
                m.save_model(q)
                log(f"  [{sub}] seed {sd} 학습 ({time.time() - t:.0f}s)")
            models.append(m)
        del dtr
        imp = pd.Series(models[0].get_score(importance_type="gain"))
        imp.index = [fs[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k for k in imp.index]
        imp = imp.sort_values(ascending=False)
        log(f"  [{sub}] gain 상위 10: " + ", ".join(f"{k}({v:.0f})" for k, v in imp.head(10).items()))
        return models

    models = train_set("noord" if args.noord else ".", feats)
    base_models = train_set("noord_base", feats0) if args.noord else None

    h_new, h_base, den = np.zeros(len(B1)), np.zeros(len(B1)), np.zeros(len(B1))
    for o in EVAL_FOLDS:
        FB = R.load(R.halves(o, None, A)[1])
        FB = FB[np.isin(FB["user_id"].to_numpy(), B1)].reset_index(drop=True)
        FB = add_feats(FB, embs[o])
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        d = np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        u, i = FB["user_id"].to_numpy(), FB["item_id"].to_numpy()
        pn = np.mean([R.predict(m, FB, feats, ROUNDS) for m in models], axis=0)
        if args.noord:
            pb = np.mean([R.predict(m, FB, feats0, ROUNDS) for m in base_models], axis=0)
        else:
            pb = np.load(OUTPUT_DIR / f"sean237333_V6_predB1_o{o}_exp9_f8.npy")
        np.save(EDIR / f"predB1_o{o}{'_noord' if args.noord else ''}.npy", pn.astype(np.float32))
        hn, hb = hits(u, i, pn, gt1, B1), hits(u, i, pb, gt1, B1)
        log(f"  fold {o}: 새 feature {hn.sum() / d.sum():.5f} | 기준(실험 9) {hb.sum() / d.sum():.5f}")
        h_new += hn
        h_base += hb
        den += d
        del FB
    cond = "순서 feature 제외" if args.noord else "순서 feature 포함"
    log(f"== 3-fold ({cond}): + FREEDOM feature {h_new.sum() / den.sum():.5f} vs 기준 {h_base.sum() / den.sum():.5f}")
    paired(f"+ FREEDOM feature − 기준 ({cond})", h_new, h_base, den)
    np.savez(OUTPUT_DIR / f"sean237333_hits3f_exp14{'_noord' if args.noord else ''}.npz", B1=B1, den=den, new=h_new, base=h_base)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
