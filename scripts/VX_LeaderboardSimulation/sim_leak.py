"""[V9 관문 2] 메타 평점 수·평균 평점 누수를 실제와 같게 맞춘 가짜 리더보드 — 담당: kwonyeonghun (권영훈)

item_meta의 rating_number / average_rating은 주최 측이 train 전체로 다시 계산한 값이다 (100% 일치).
  실제: 학습 fold에서는 '메타 개수 − fold train 개수 = 그 상품의 숨긴 정답 수' (누수), test에서는 차이가 항상 0.
  처음 가짜 리더보드: 메타가 train 전체 그대로라 배포 fold에서도 누수 → 실제와 다름.
여기서는 가짜 리더보드의 '메타'를 보이는 이력 V로 다시 계산해 넣는다 → 안쪽 fold는 누수, 배포 fold는 누수 없음 (실제와 같음).

  cur    : V8과 같은 feature (누수 열 포함)  → (1) 분위 매핑이 실제처럼 +2% 안팎인지 재현 검증
  noleak : 누수 열 i_rating_number, i_avg_rating을 뺀 feature → (2) V9 후보: 누수를 없애면 오르는가
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "V8_MultiFold16_RankerBlend"))
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sim_features import path as fpath, sim_split  # noqa: E402
from sim_gate import D, OLD_BIT, SEEDS, split_file, xgb_pred  # noqa: E402

from src.config import K, N_ITEMS  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402

LEAK = ["i_rating_number", "i_avg_rating"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="random", choices=["random", "temporal"])
    mode = ap.parse_args().mode
    pre = "" if mode == "random" else "T_"
    t0 = time.time()
    V, H = sim_split(mode)
    log(f"가짜 test 방식: {mode}, 정답 {len(H):,}건")
    cnt = np.bincount(V["item_id"], minlength=N_ITEMS)
    avg = V.groupby("item_id")["rating"].mean().reindex(range(N_ITEMS)).to_numpy(np.float64)
    rn_V, ar_V = np.log1p(cnt).astype(np.float32), avg.astype(np.float32)

    def fix(F):
        i = F["item_id"].to_numpy()
        F["i_rating_number"], F["i_avg_rating"] = rn_V[i], ar_V[i]
        return F

    def fixed_sub(p):
        out = p.with_name(p.stem + "fx.pkl")
        if not out.exists():
            pd.to_pickle(fix(pd.read_pickle(p)), out)
        return out

    gt = gt_from_df(H)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    B1 = np.random.default_rng(1).choice(B, len(B) // 3, replace=False)
    B2 = np.array(sorted(set(B.tolist()) - set(B1.tolist())))
    den = np.array([min(len(gt[u]), K) for u in B2], np.float64)
    dA, dB = split_file(fpath(mode=mode), A, "A", "B")
    _, dB2 = split_file(dB, B1, "B1", "B2", drop_base=False)
    pa, pb = zip(*[split_file(fpath(k, 0.1, mode), A, "A", "B") for k in (1, 2, 3)])

    subs = [fixed_sub(MF.sub_file(a)) for a in pa]
    dva = fixed_sub(MF.sub_file(pb[0]))
    feats_all = R.feats_of(pd.read_pickle(subs[0]).iloc[:5], "raw")
    variants = {f"{pre}fx_cur": feats_all, f"{pre}fx_noleak": [c for c in feats_all if c not in LEAK]}
    for name, feats in variants.items():
        (D / name).mkdir(exist_ok=True)
        log(f"[{name}] feature {len(feats)}개")
        MF.train_xgb(D / name, subs, feats, SEEDS, dva)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")

    def frame(F, pred):
        return pd.DataFrame({"pred": pred, "old": ((F["src"].to_numpy() & OLD_BIT) != 0).astype(np.int8)},
                            index=R._key(F))

    def hits(X):
        key = X.index.to_numpy()
        rec = R.top_k(key // 100000, key % 100000, X["pred"].to_numpy())
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in B2], np.float64)

    def share(X):
        key = X.index.to_numpy()
        return R._share_old(key // 100000, X["pred"].to_numpy(), X["old"].to_numpy()) * 100

    fr = {}
    OB = fix(R.load(dB2))
    gap0 = np.mean(np.expm1(OB["i_rating_number"].to_numpy()).round() == np.expm1(OB["i_pop"].to_numpy()).round())
    log(f"배포 fold: 메타 개수 == 보이는 개수인 후보 비율 {gap0:.1%} (실제 test와 같이 100%여야 함)")
    for name, feats in variants.items():
        fr[f"{name}:raw"] = frame(OB, xgb_pred(D / name, OB, feats))
    del OB
    OBq = fix(R.load(dB2))
    ref = fix(pd.read_pickle(pb[0]).sample(1_500_000, random_state=0))
    R.qmap(OBq, ref, [c for c in feats_all if not c.startswith(("r_", "z_"))])
    del ref
    for name, feats in variants.items():
        fr[f"{name}:Q"] = frame(OBq, xgb_pred(D / name, OBq, feats))
    del OBq
    Ps = {name: [] for name in variants}
    for b in pb:
        F = fix(R.load(b))
        F = F[np.isin(F["user_id"].to_numpy(), B2) & (F["y"].to_numpy() == 0)]
        for name, feats in variants.items():
            Ps[name].append(frame(F, xgb_pred(D / name, F, feats)))
        del F
    for name in variants:
        fr[f"{name}:P"] = R._avg_subsamples(Ps[name], len(Ps[name]))
        fr[f"{name}:mix"] = R._blend(fr[f"{name}:Q"], fr[f"{name}:P"], 0.5)

    res = {}
    log("== 누수를 실제와 맞춘 가짜 리더보드 Recall@20 (B2 유저) | top-20 새 출처 비율")
    for k, X in fr.items():
        res[k] = hits(X)
        log(f"  {k:15s} {res[k].sum() / den.sum():.5f} | 새 출처 {share(X):5.2f}%")
    np.savez(D / f"hits_{pre}fx.npz", B2=B2, den=den, **{k.replace(":", "_"): v for k, v in res.items()})
    log("== (1) 재현 검증: 실제 리더보드 분위 매핑 +2.0%, 혼합(Q+P) − 분위 매핑 +0.44%")
    R.paired("cur 분위 매핑 − 그대로", res[f"{pre}fx_cur:Q"], res[f"{pre}fx_cur:raw"], den)
    R.paired("cur 혼합 − 분위 매핑", res[f"{pre}fx_cur:mix"], res[f"{pre}fx_cur:Q"], den)
    log("== (2) 누수 제거 (기준: 지금 방식 cur 혼합)")
    for k in ("fx_noleak:raw", "fx_noleak:Q", "fx_noleak:mix"):
        R.paired(f"{pre}{k} − {pre}fx_cur:mix", res[pre + k], res[f"{pre}fx_cur:mix"], den)
    R.paired("noleak 그대로 − cur 그대로", res[f"{pre}fx_noleak:raw"], res[f"{pre}fx_cur:raw"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
