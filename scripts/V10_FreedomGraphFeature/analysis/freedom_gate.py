"""[V10 관문] FREEDOM 점수·순위를 랭커 특징으로 넣으면 오르는가 — 작은 규모 확인 — 담당: kwonyeonghun (권영훈)

학습 fold 3개(분할 시드 42·1·2, A 유저, 오답 20% 표본)로 XGBoost를 두 번 학습 (시드 2개씩):
  기준 = V9과 같은 feature 98개 (GFF 관문의 기준 모델 재사용),  FREEDOM = + fr_s, fr_rank (60 에폭, analysis/freedom_check.py)
조기 종료 = fold 42 B 유저 표본, 평가 = fold 42 B 유저 전체 후보 (18,022명). 같은 후보에 대한 짝 비교.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
import gpu  # noqa: E402
from freedom import FreedomModel, item_graph  # noqa: E402
from gnoesj_features import load_meta_arrays  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

FOLDS = [42, 1, 2]
SEEDS = (42, 43)
D = OUTPUT_DIR / "V10_gate"
NEW = ["fr_s", "fr_rank"]
EPOCHS = 60


def with_fr(path, G):
    """표본 파일에 fr_s, fr_rank를 붙인 사본 (…f.pkl)."""
    out = path.with_name(path.stem + "f.pkl")
    if not out.exists():
        F = pd.read_pickle(path)
        F["fr_s"], F["fr_rank"] = G.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())
        pd.to_pickle(F, out)
    return out


def main():
    t0 = time.time()
    D.mkdir(exist_ok=True)
    train = load_train()
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[x]), K) for x in usB], float)

    paths, side = {}, D / "o42_B_fr.npy"
    E_st = gpu.load_st_embeddings()
    IG = item_graph(load_meta_arrays(), E_st)
    for o in FOLDS:
        t = time.time()
        a_half, b_half = R.halves(o, None, A)
        need = [MF.sub_file(a_half)] + ([MF.sub_file(b_half)] if o == SEED else [])
        if all(q.with_name(q.stem + "f.pkl").exists() for q in need) and (o != SEED or side.exists()):
            paths[o] = [q.with_name(q.stem + "f.pkl") for q in need]
            continue
        G = FreedomModel(split_per_user(train, seed=o)[0], E_st, IG)
        G.train_epochs(EPOCHS)
        paths[o] = [with_fr(q, G) for q in need]
        if o == SEED and not side.exists():
            F = pd.read_pickle(b_half)
            np.save(side, np.stack(G.features(F["user_id"].to_numpy(), F["item_id"].to_numpy())))
            del F
        del G
        log(f"fold {o}: FREEDOM 학습·특징 계산 ({time.time() - t:.0f}s)")
    tr_paths = [paths[o][0] for o in FOLDS]
    dva = paths[SEED][1]
    base = R.feats_of(pd.read_pickle(tr_paths[0]).iloc[:5], "raw")
    base = [c for c in base if c not in NEW]
    variants = {"base": base, "fr": base + NEW}
    for name, feats in variants.items():  # 실제 실행에서 base는 GFF 관문이 같은 행·같은 feature로 학습해 둔 것을 재사용함
        (D / name).mkdir(exist_ok=True)
        MF.train_xgb(D / name, tr_paths, feats, SEEDS, dva)

    import xgboost as xgb

    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
    OB = R.load(R.halves(SEED, None, A)[1])
    assert np.array_equal(OB["user_id"].to_numpy(), u) and np.array_equal(OB["item_id"].to_numpy(), i)
    OB["fr_s"], OB["fr_rank"] = np.load(side)
    y = OB["y"].to_numpy()
    rg = OB["fr_rank"].to_numpy()
    log(f"후보 안 정답의 FREEDOM 전체 순위: 20위 안 {np.mean(rg[y == 1] <= 20):.1%}, 100위 안 {np.mean(rg[y == 1] <= 100):.1%}")

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], float)

    H = {}
    for name, feats in variants.items():
        p = np.zeros(len(OB))
        for s in SEEDS:
            m = xgb.Booster()
            m.load_model(D / name / f"xgb_s{s}.json")
            nt = int((D / name / f"xgb_s{s}.trees").read_text())
            for a in range(0, len(OB), 2_000_000):
                d = xgb.DMatrix(OB.iloc[a:a + 2_000_000][feats].to_numpy(np.float32), feature_names=list(feats))
                p[a:a + 2_000_000] += m.predict(d, iteration_range=(0, nt))
        H[name] = hits(p)
        log(f"  {name}: Recall@20 {H[name].sum() / den.sum():.5f}")
        if name == "fr":
            imp = m.get_score(importance_type="gain")
            tot = sum(imp.values())
            top = sorted(imp.items(), key=lambda kv: -kv[1])[:12]
            log("  FREEDOM 모델 중요도 상위: " + ", ".join(f"{k} {v / tot:.3f}" for k, v in top))
    H["fr_alone"] = hits(-rg)
    log(f"  (참고) FREEDOM 단독 순위로 추천: {H['fr_alone'].sum() / den.sum():.5f}")
    R.paired("FREEDOM 특징 추가 − 기준 (XGBoost, fold 3개)", H["fr"], H["base"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
