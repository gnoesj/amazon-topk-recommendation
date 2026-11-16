"""V2 점검: (1) A로 학습·B로 평가한 로컬 점수 (원점수 포함 raw / 스케일 무관 sf), V1과 비교
            (2) 실제 제출용 feature에서 top-20 구성이 검증 때와 얼마나 달라지는가 (raw / sf / raw+qmap)
usage: python -I v2_check2.py <root>"""
import sys
import time

import numpy as np
import pandas as pd

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import ranker as R  # noqa: E402
from features import BIT  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

R.KIND = "xgb"
R.XGB_PARAMS["eta"] = R.LGB_PARAMS["learning_rate"] = float(sys.argv[1]) if len(sys.argv) > 1 else 0.03
OLD = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]  # 최재성 v4 때부터 있던 후보 출처
SEEDS = (42, 43)
train = load_train()
_, va = split_per_user(train, seed=SEED)
gt = gt_from_df(va)
users = np.array(sorted(gt))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
den = np.array([min(len(gt[u]), K) for u in usB], np.float64)


def top_rows(u, pred, k=K):
    o = np.lexsort((-pred, u))
    uo = u[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(uo)]))
    return o[(np.arange(len(uo)) - start) < k]


def hits_of(u, i, pred):
    rec = R.top_k(u, i, pred)
    return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)


t = time.time()
trainA = pd.concat([R.load_train_part(R.halves(o, None, A)[0]) for o in (42, 1, 2)], ignore_index=True)
n_train = len(trainA)
feats = {m: R.feats_of(trainA, m) for m in ("raw", "sf")}
dtr = {m: R.dmat(trainA, feats[m]) for m in feats}
del trainA
OB = R.load(R.halves(SEED, None, A)[1])
posB = R.with_pos(OB)
dva = {m: R.dmat(posB, feats[m], ref=dtr[m]) for m in feats}  # V1과 같은 방식: 평가 fold의 B 유저로 early stopping
del posB
print(f"준비 {time.time() - t:.0f}s | 학습 {n_train:,}행 (fold 3개, A 유저), feature raw {len(feats['raw'])}개 / sf {len(feats['sf'])}개, lr {R.XGB_PARAMS['eta']}")
uB, iB, srcB = OB["user_id"].to_numpy(), OB["item_id"].to_numpy(), OB["src"].to_numpy()
models, H, share_val = {}, {}, {}
for m in feats:
    models[m], hs, sh = [], [], []
    for seed in SEEDS:
        t = time.time()
        mdl, n = R.fit(dtr[m], seed, dva[m])
        p = R.predict(mdl, OB, feats[m], n)
        hs.append(hits_of(uB, iB, p))
        sh.append(np.mean((srcB[top_rows(uB, p)] & OLD) == 0))
        models[m].append((mdl, n))
        print(f"  [{m}] seed {seed}: Recall@20 {hs[-1].sum() / den.sum():.5f}  trees {n}  top-20 중 새 출처 {sh[-1] * 100:.2f}%  ({time.time() - t:.0f}s)")
    H[m], share_val[m] = np.mean(hs, axis=0), float(np.mean(sh))
    np.save(OUTPUT_DIR / f"kwonyeonghun_hitsB_V2_{m}.npy", np.stack([usB, H[m], den]))
print("== 로컬 점수 (B 유저, 시드 평균)")
for m in feats:
    print(f"  V2 {m}: {H[m].sum() / den.sum():.5f}")
R.paired("sf − raw", H["sf"], H["raw"], den)
for name, f in (("V1 XGBoost(lr .05, 시드 1)", "kwonyeonghun_hitsB_v6_xgb.npy"), ("V1 LightGBM(lr .05, 시드 1)", "kwonyeonghun_hitsB_v6.npy"),
                ("V1+새 feature 전부(XGB, 시드 2)", "kwonyeonghun_hitsB_v6_addon_all.npy")):
    if (OUTPUT_DIR / f).exists():
        u0, h0, _ = np.load(OUTPUT_DIR / f)
        print(f"  {name}: {h0.sum() / den.sum():.5f}")
        R.paired(f"V2 raw − {name}", H["raw"], h0, den)
imp = pd.Series(models["raw"][0][0].get_score(importance_type="total_gain")).reindex(feats["raw"]).fillna(0)
imp = (imp / imp.sum()).sort_values(ascending=False)
print("  중요도 상위 12: " + ", ".join(f"{k} {v:.3f}" for k, v in imp.head(12).items()))
print("  새 feature 중요도 합: 날짜 근접 %.4f, 속성 %.4f" % (imp[[c for c in imp.index if c.endswith(("w1", "w7", "w30"))]].sum(), imp[["a_tag", "a_mat"]].sum()))
ref = OB[[c for c in feats["raw"] if not c.startswith(("r_", "z_"))]].sample(1_500_000, random_state=0)
del OB, dtr, dva

print("== 실제 제출용 feature (이력 100%), 같은 B 유저: top-20 중 새 출처 후보 비율")
TB = R.load(R.halves(None, None, A)[1])
uT, srcT = TB["user_id"].to_numpy(), TB["src"].to_numpy()
for m in feats:
    s = np.mean([np.mean((srcT[top_rows(uT, R.predict(mdl, TB, feats[m], n))] & OLD) == 0) for mdl, n in models[m]])
    print(f"  [{m}] 검증 {share_val[m] * 100:.2f}% → 제출 {s * 100:.2f}%  (비율 {s / share_val[m]:.2f})")
R.qmap(TB, ref, list(ref.columns))
s = np.mean([np.mean((srcT[top_rows(uT, R.predict(mdl, TB, feats['raw'], n))] & OLD) == 0) for mdl, n in models["raw"]])
print(f"  [raw + qmap] 검증 {share_val['raw'] * 100:.2f}% → 제출 {s * 100:.2f}%  (비율 {s / share_val['raw']:.2f})")
print("  트리 수: " + ", ".join(f"{m} {[n for _, n in models[m]]}" for m in feats))
