"""[V11 순위 목적 1단계] XGBoost 학습 목적: binary(지금) vs 순위(LambdaMART 계열) — fold 3개 확인 실험 — 담당: kwonyeonghun (권영훈)

근거: 대회 지표는 유저마다 정확히 20개를 추천 → 유저 안의 순서만 점수에 영향.
  지금 랭커 3종(XGBoost·CatBoost·신경망)은 모두 binary 목적이라 유저 사이 확률 크기까지 맞추는 데 용량을 씀.
  순위 목적(rank:ndcg·rank:pairwise, OTTO 상위 해법들의 LightGBM lambdarank와 같은 계열)은 유저 안 순서만 학습
  → 지표와 직접 맞고, 틀리는 방식이 달라 섞을 가치(랭커 다양성: V6·V7·V10에서 매번 리더보드로 이어짐)가 있을 수 있음.
설정: 특징·학습 파일·조기 종료 파일은 rev_gate.py의 v10과 같음 (특징 100개, fold 42·1·2 A 유저 표본, fold 42 B 표본).
  binary 모델은 V11_gate/v10에 이미 있음 (Recall@20 0.07904) → 그대로 씀.
  순위 모델: 그룹 = (파일, 유저). 표본 파일은 오답을 20%만 남겼으므로 표본 안 상위 4~5위 ≈ 전체 후보 상위 20위.
    → ndcg_t5 = rank:ndcg를 상위 5위에 집중 (전체 상위 20위에 해당), ndcg_t20 = 상위 20위, pairwise = rank:pairwise.
    조기 종료 지표 = pre@4 (표본 안 상위 4개 중 정답 수 → 전체 정답 수에 비례하는 대회 지표와 같은 방향).
비교 (fold 42 B 유저 18,022명, 전체 후보), 미리 정한 판정:
  1) 단일 모델: rank s42 vs binary s42 / 2시드 평균: rank vs binary
  2) 섞기 (모델 수를 같게 — 시드 섞기 효과와 구분): z(binary s42) + z(rank s42) vs z(binary s42) + z(binary s43)
     z = 유저 안 표준화한 점수(binary는 logit), 비중 0.5 고정 (고르지 않음).
  섞기 이득이 가장 큰 변형을 2단계(fold 32개로 학습 → V10 로컬 3종 혼합에 추가, rank_local.py)로 넘긴다.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402,F401  (경로 설정)
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = [42, 1, 2]
SEEDS = (42, 43)
D = OUTPUT_DIR / "V11_gate"
QSTRIDE = 1_000_000  # 그룹 번호 = 파일 순번 * QSTRIDE + user_id (다른 fold의 같은 유저는 다른 그룹)
VARIANTS = {
    "ndcg_t5": dict(objective="rank:ndcg", lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=5),
    "ndcg_t20": dict(objective="rank:ndcg", lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=20),
    "pairwise": dict(objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=4),
}
EVAL = ["ndcg@5", "pre@4"]  # 마지막 지표로 조기 종료


def sorted_frame(path, feats):
    F = pd.read_pickle(path)
    F = F.sort_values("user_id", kind="stable")
    return F[feats], F["y"].to_numpy(), F["user_id"].to_numpy(np.int64)


def rank_dmat(paths, feats):
    import xgboost as xgb

    class Stream(xgb.DataIter):
        def __init__(self):
            self.i = 0
            super().__init__()

        def next(self, input_data):
            if self.i == len(paths):
                return False
            X, y, us = sorted_frame(paths[self.i], feats)
            assert us.max() < QSTRIDE
            input_data(data=X, label=y, qid=(self.i * QSTRIDE + us).astype(np.uint32))
            self.i += 1
            return True

        def reset(self):
            self.i = 0

    return xgb.QuantileDMatrix(Stream(), max_bin=R.XGB_PARAMS["max_bin"])


def train_rank(mdir, paths, feats, seeds, dva_path, params, evals=EVAL, early=150):
    import xgboost as xgb

    todo = [s for s in seeds if not (mdir / f"xgb_s{s}.json").exists()]
    if not todo:
        return
    t = time.time()
    dtr = rank_dmat(paths, feats)
    Xv, yv, uv = sorted_frame(dva_path, feats)
    dva = xgb.QuantileDMatrix(Xv, yv, qid=uv.astype(np.uint32), ref=dtr, max_bin=R.XGB_PARAMS["max_bin"])
    del Xv
    log(f"[rank] 학습 행렬 준비 ({len(paths)}개 파일, {time.time() - t:.0f}s)")
    for s in todo:
        t = time.time()
        p = {**R.XGB_PARAMS, **params, "eval_metric": list(evals), "seed": s}
        res = {}
        m = xgb.train(p, dtr, 6000, evals=[(dva, "val")], early_stopping_rounds=early, evals_result=res, verbose_eval=False)
        nt = m.best_iteration + 1
        m.save_model(mdir / f"xgb_s{s}.json")
        (mdir / f"xgb_s{s}.trees").write_text(str(nt))
        log(f"[rank] {mdir.name} seed {s}: 트리 {nt}개, 검증 " +
            ", ".join(f"{k} {v[nt - 1]:.4f}" for k, v in res["val"].items()) + f" ({time.time() - t:.0f}s)")
    del dtr, dva


def main():
    import xgboost as xgb

    t0 = time.time()
    train = load_train()
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)

    paths = {}
    for o in FOLDS:  # rev_gate.py와 같은 파일 (필요한 반쪽만)
        a_half, b_half = R.halves(o, None, A)
        need = [MF.sub_file(a_half)] + ([MF.sub_file(b_half)] if o == SEED else [])
        paths[o] = [q.with_name(q.stem + "f.pkl") for q in need]
    tr_paths, dva = [paths[o][0] for o in FOLDS], paths[SEED][1]
    assert all(q.exists() for q in tr_paths + [dva]), tr_paths + [dva]
    feats = R.feats_of(pd.read_pickle(tr_paths[0]).iloc[:5], "raw")
    assert "fr_s" in feats and "fr_rank" in feats and len(feats) == 100, len(feats)
    log(f"학습 파일 {[q.name for q in tr_paths]}, 조기 종료 {dva.name}, 특징 {len(feats)}개")
    for name, params in VARIANTS.items():
        (D / f"rank_{name}").mkdir(parents=True, exist_ok=True)
        train_rank(D / f"rank_{name}", tr_paths, feats, SEEDS, dva, params)

    # ── 평가: fold 42 B 유저 전체 후보
    t = time.time()
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    OB = R.load(R.halves(SEED, None, A)[1])
    assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
    OB["fr_s"], OB["fr_rank"] = np.load(OUTPUT_DIR / "V10_freedom" / "o42_B.npy")
    X = OB[feats].to_numpy(np.float32)
    del OB
    log(f"B 유저 후보 {len(u):,}행 준비 ({time.time() - t:.0f}s)")

    y = np.isin(u.astype(np.int64) * 100000 + i, va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy())
    pos = np.searchsorted(usB, u)
    assert np.array_equal(usB[pos], u)
    nU = len(usB)
    cnt = np.bincount(pos, minlength=nU).astype(float)

    def hits(score):
        o = np.lexsort((-score, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        top = o[(np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))) < K]
        top = top[y[top]]
        return np.bincount(pos[top], minlength=nU).astype(float)

    def uz(s):
        s = s.astype(np.float64)
        mu = np.bincount(pos, s, nU) / cnt
        sd = np.sqrt(np.maximum(np.bincount(pos, s * s, nU) / cnt - mu ** 2, 1e-12))
        return (s - mu[pos]) / sd[pos]

    def margins(mdir):
        out = {}
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(mdir / f"xgb_s{s}.json")
            nt = int((mdir / f"xgb_s{s}.trees").read_text())
            p = np.empty(len(u), np.float32)
            for a in range(0, len(u), 2_000_000):
                p[a:a + 2_000_000] = m.predict(xgb.DMatrix(X[a:a + 2_000_000], feature_names=list(feats)),
                                               iteration_range=(0, nt), output_margin=True)
            out[s] = p
        return out

    rate = lambda h: h.sum() / den.sum()  # noqa: E731
    sig = lambda z: 1 / (1 + np.exp(-z.astype(np.float64)))  # noqa: E731
    Mb = margins(D / "v10")
    hb = {s: hits(Mb[s]) for s in SEEDS}
    hb2 = hits(sig(Mb[42]) + sig(Mb[43]))  # rev_gate.py와 같은 2시드 확률 평균
    zb = {s: uz(Mb[s]) for s in SEEDS}
    hbb = hits(zb[42] + zb[43])
    log(f"binary: s42 {rate(hb[42]):.5f}, s43 {rate(hb[43]):.5f}, 2시드 확률 평균 {rate(hb2):.5f} "
        f"(rev_gate 0.07904), 2시드 z 평균 {rate(hbb):.5f}")
    np.savez(D / "rank_gate_binary.npz", **{f"m{s}": Mb[s] for s in SEEDS})

    for name in VARIANTS:
        Mr = margins(D / f"rank_{name}")
        np.savez(D / f"rank_gate_{name}.npz", **{f"m{s}": Mr[s] for s in SEEDS})
        hr = {s: hits(Mr[s]) for s in SEEDS}
        zr = {s: uz(Mr[s]) for s in SEEDS}
        hrr = hits(zr[42] + zr[43])
        log(f"== {name}: 단일 s42 {rate(hr[42]):.5f}, s43 {rate(hr[43]):.5f}, 2시드 {rate(hrr):.5f}")
        R.paired(f"{name} 단일 − binary 단일 (s42)", hr[42], hb[42], den)
        R.paired(f"{name} 2시드 − binary 2시드 (z 평균)", hrr, hbb, den)
        hm = {s: hits(zb[s] + zr[s]) for s in SEEDS}
        log(f"   섞기 binary+{name} (같은 시드끼리): s42 {rate(hm[42]):.5f}, s43 {rate(hm[43]):.5f} | 기준 binary s42+s43 {rate(hbb):.5f}")
        R.paired(f"섞기 binary s42 + {name} s42 − binary s42 + s43", hm[42], hbb, den)
        R.paired(f"섞기 binary s43 + {name} s43 − binary s42 + s43", hm[43], hbb, den)
        h4 = hits(zb[42] + zb[43] + zr[42] + zr[43])
        log(f"   참고(모델 수 다름): binary 2 + {name} 2 = {rate(h4):.5f}, 비중 스윕 " + ", ".join(
            f"w{w}: {rate(hits((1 - w) * (zb[42] + zb[43]) + w * (zr[42] + zr[43]))):.5f}" for w in (0.3, 0.5, 0.7)))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
