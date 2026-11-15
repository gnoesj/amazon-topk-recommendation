"""실험 공통 도구 — 담당: gnoesj (최재성)

v4 fold 캐시(outputs/gnoesj_F_s{seed}_c150_v4.pkl)를 불러와 feature를 덧붙이고,
gnoesj_ranker.py와 같은 방식(A 유저 학습 / B 유저 Recall@20)으로 비교한다.
좋아진 구성은 make_submission()으로 바로 제출 파일까지 만든다.
결과는 outputs/gnoesj_exp_results.jsonl 에 한 줄씩 쌓인다.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
from gnoesj_features import FeatureBuilder, load_meta_arrays, load_st_embeddings  # noqa: E402
from gnoesj_ranker import CLIP_PATH, DROP, PARAMS, VERSION, top_k, with_pos  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

SEEDS = (42, 1, 2)
THRESH = 0.0014  # B 유저 Recall@20 표준오차 ≈ 노이즈 크기
RESULTS = OUTPUT_DIR / "gnoesj_exp_results.jsonl"
RANK_OBJ = ("lambdarank", "rank_xendcg")
train = load_train()


def log(msg):
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def to_X(df):
    return sp.csr_matrix((np.ones(len(df), np.float32), (df["user_id"], df["item_id"])), shape=(N_USERS, N_ITEMS))


def gather(F, score_fn, batch=2048):
    """score_fn(users) -> dense (len(users), N_ITEMS). F의 (user,item) 위치 값을 모은다."""
    u = F["user_id"].to_numpy()
    i = F["item_id"].to_numpy()
    out = np.zeros(len(F), np.float32)
    users = np.unique(u)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        m = (u >= ub[0]) & (u <= ub[-1])
        S = score_fn(ub)
        out[m] = S[np.searchsorted(ub, u[m]), i[m]]
    return out


def add_rank(F, col):
    F["r_" + col] = F.groupby("user_id")[col].rank(ascending=False, method="min").astype(np.float32)


def run_lengths(u):
    """연속된 같은 user_id 묶음 크기 (lambdarank group). fold를 이어 붙여도 안전."""
    cut = np.flatnonzero(np.diff(u)) + 1
    return np.diff(np.concatenate([[0], cut, [len(u)]]))


def rank_blend(F, preds, weights=None):
    """유저 안 순위 평균으로 여러 랭커를 섞는다 (점수 스케일이 달라도 됨)."""
    weights = weights or [1.0] * len(preds)
    g = F["user_id"].to_numpy()
    s = sum(w * pd.Series(p).groupby(g).rank(ascending=False).to_numpy() for w, p in zip(weights, preds))
    return -s / sum(weights)


def record(**kw):
    kw["time"] = f"{datetime.now():%m/%d %H:%M}"
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def load_M():
    M = load_meta_arrays()
    M["st"] = load_st_embeddings()
    if CLIP_PATH.exists():
        M["clip"] = np.load(CLIP_PATH)
    return M


def _dataset(F, feats, params):
    ds = lgb.Dataset(F[feats], F["y"], free_raw_data=False)
    if params.get("objective") in RANK_OBJ:
        ds.set_group(run_lengths(F["user_id"].to_numpy()))
    return ds


class Bench:
    def __init__(self, add=None, version=VERSION):
        """add(F, tr) -> F : 각 fold에 그 fold의 tr(학습용 이력)로 feature를 덧붙인다."""
        self.add = add
        self.folds = {}
        for s in SEEDS:
            t = time.time()
            F = pd.read_pickle(OUTPUT_DIR / f"gnoesj_F_s{s}_c150_{version}.pkl")
            if add:
                F = add(F, split_per_user(train, seed=s)[0])
            self.folds[s] = F
            log(f"fold {s} 준비 ({time.time() - t:.0f}s)")
        F = self.folds[42]
        _, va = split_per_user(train)
        gt = gt_from_df(va)
        users = np.array(sorted(gt))
        A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
        is_a = np.isin(F["user_id"].to_numpy(), A)
        self.FB = F[~is_a].reset_index(drop=True)
        self.gtB = {u: gt[u] for u in self.FB["user_id"].unique()}
        self.vB = with_pos(self.FB)
        self.trA = pd.concat([with_pos(F[is_a])] + [E[np.isin(E["user_id"].to_numpy(), A)]
                                                     for s, E in self.folds.items() if s != 42])
        self.base = [c for c in F.columns if c not in DROP and "clip" not in c.split("_")]
        self._Ft = None

    def run(self, name, feats, params=None, rounds=5000):
        p = {**PARAMS, **(params or {})}
        if p.get("objective") in RANK_OBJ:
            p.setdefault("metric", "ndcg")
            p.setdefault("eval_at", [20])
        t = time.time()
        m = lgb.train(p, _dataset(self.trA, feats, p), rounds, valid_sets=[_dataset(self.vB, feats, p)],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        pred = m.predict(self.FB[feats], num_iteration=m.best_iteration)
        r = recall_at_k(top_k(self.FB.assign(pred=pred), "pred"), self.gtB)
        log(f"{name:<44} feat={len(feats):<3} it={m.best_iteration:<5} Recall@20={r:.5f} ({time.time() - t:.0f}s)")
        record(name=name, recall=round(r, 5), n_feat=len(feats), it=m.best_iteration, params=params or {})
        return dict(name=name, r=r, pred=pred, feats=feats, params=params or {}, it=m.best_iteration)

    def blend_score(self, preds, weights=None):
        return recall_at_k(top_k(self.FB.assign(pred=rank_blend(self.FB, preds, weights)), "pred"), self.gtB)

    def hits(self, pred):
        """유저별 적중 수 (B 유저 정렬 순서). Recall@20 = hits.sum() / self.denom.sum()"""
        rec = top_k(self.FB.assign(pred=pred), "pred")
        us = sorted(self.gtB)
        if not hasattr(self, "denom"):
            self.denom = np.array([min(len(self.gtB[u]), 20) for u in us], np.float64)
        return np.array([len(set(rec.get(u, [])) & set(self.gtB[u])) for u in us], np.float64)

    def compare(self, pred_a, pred_b, name="", n_boot=2000, seed=0):
        """paired bootstrap (유저 단위 재표본): b − a 의 Recall 차이와 95% 신뢰구간.
        같은 유저로 비교하므로 단일 점수의 표준오차(±0.0014)보다 훨씬 작은 차이도 판별할 수 있다."""
        ha, hb = self.hits(pred_a), self.hits(pred_b)
        d, den = hb - ha, self.denom
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        boots = d[idx].sum(1) / den[idx].sum(1)
        diff = d.sum() / den.sum()
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = float((boots <= 0).mean())
        log(f"[paired] {name:<40} 차이 {diff:+.5f} ({diff / (ha.sum() / den.sum()):+.1%})  "
            f"95% CI [{lo:+.5f}, {hi:+.5f}]  P(차이≤0)={p:.3f}")
        record(name=f"[paired] {name}", diff=round(diff, 5), ci=[round(lo, 5), round(hi, 5)], p_le0=round(p, 3))
        return diff, lo, hi

    def test_frame(self):
        if self._Ft is None:
            cache = OUTPUT_DIR / f"gnoesj_Ft_c150_{VERSION}.pkl"
            if cache.exists():
                Ft = pd.read_pickle(cache)
            else:
                log("test feature 생성 (전체 train, 1회만)")
                Ft = FeatureBuilder(train, load_M()).build(load_test_users(), n_cand=150)
                pd.to_pickle(Ft, cache)
            if self.add:
                Ft = self.add(Ft, train)
            self._Ft = Ft.reset_index(drop=True)
        return self._Ft

    def make_submission(self, name, runs, weights=None, n_seeds=None):
        """runs: run() 결과 리스트. 각 구성을 전체 fold·유저로 재학습(1.1×best_it) → test 예측 → 순위 평균."""
        n_seeds = n_seeds or (3 if len(runs) == 1 else 1)
        full = pd.concat([with_pos(self.folds[42])] + [E for s, E in self.folds.items() if s != 42])
        Ft = self.test_frame()
        preds = []
        for rr in runs:
            p = {**PARAMS, **rr["params"]}
            ds = _dataset(full, rr["feats"], p)
            ms = [lgb.train({**p, "seed": 42 + k}, ds, int(rr["it"] * 1.1)) for k in range(n_seeds)]
            preds.append(np.mean([m.predict(Ft[rr["feats"]]) for m in ms], axis=0))
            log(f"  제출용 재학습 완료: {rr['name']}")
        del full
        score = preds[0] if len(preds) == 1 else rank_blend(Ft, preds, weights)
        test_users = load_test_users()
        path = save_submission(top_k(Ft.assign(pred=score), "pred"), test_users, name, seen=user_item_sets(train))
        record(name=f"[제출 파일] {name}", path=path, parts=[r["name"] for r in runs])
        return path
