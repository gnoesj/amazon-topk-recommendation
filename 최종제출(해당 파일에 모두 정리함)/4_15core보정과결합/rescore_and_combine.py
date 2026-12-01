"""15-core 보정 → 주 시스템 A·B 순위 평균 → 리뷰 선호 시스템과 RRF 결합 (최종 제출 파일) — 담당: kwonyeonghun (권영훈)

한 번 실행에 주 시스템 하나(--system-dir)를 다룬다:
  1) 점수 재현: 그 시스템 5단계(step5_blend_predict.py)와 같은 혼합 — Q·P 예측(outputs/V13 또는 V14)을 신경망 비중으로 섞고 0.5·Q + 0.5·P.
     --third rank 이면 주 시스템 B의 최종 점수 = (1 − w)·σ(a·순위 학습 XGBoost 점수 + b) + w·MLP (7단계 캐시, w·a·b는 6·7단계 결과).
  2) 15-core 보정: 상품마다 점수 × b(c)^β, b(c) = E[test | train 등장 c] / 비례 기대 (estimate_kcore_prior.py, c > 30은 평균값). β = 0.5.
  3) 사용자별 상위 100 순위. --save-ranks 면 <시스템 결과 폴더>/<tag>_kcore_b<β>_ranks100.pkl 로 저장 (다른 실행의 --pair 입력).
  4) 리뷰 선호 시스템(상위 20 CSV)과 RRF: score = w3/(60 + 리뷰 선호 순위) + 1/(60 + 주 시스템 순위), 없으면 30·700, 동점은 리뷰 선호 순위.
  --pair 를 주면 3)의 순위와 다른 시스템 순위들을 Σ 1/(60 + 순위)로 평균(상위 100 밖은 700)한 뒤 4)를 한 판도 만든다.

최종 제출(LB 0.08627) 만들기 — 주 시스템 A·B와 리뷰 선호 시스템을 모두 돌린 뒤 (저장소 루트에서):
    python ".../4_15core보정과결합/estimate_kcore_prior.py"
    python ".../4_15core보정과결합/rescore_and_combine.py" --system-dir ".../3_주시스템B_순위학습" --third rank --tag B \\
        --save-ranks --v3 submissions/<리뷰 선호 CSV>
    python ".../4_15core보정과결합/rescore_and_combine.py" --system-dir ".../1_주시스템A" --tag A \\
        --pair outputs/V14/B_kcore_b0.5_ranks100.pkl --pair-tag B --v3 submissions/<리뷰 선호 CSV>
  → submissions/<MMDD_HHMM>_A_B_kcore_b0.5_ens_v3w0.9_rrf60.csv (최종 제출 파일)
    (같은 실행에서 시스템 하나 + 리뷰 선호 판도 저장: A 0.08609, B 0.08606)
"""
import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--system-dir", required=True, help="주 시스템 코드 폴더 (1_주시스템A 또는 3_주시스템B_순위학습)")
ap.add_argument("--v3", required=True, help="리뷰 선호 시스템 제출 CSV (상위 20)")
ap.add_argument("--et", default=str(ROOT / "outputs" / "kcore_Et.npy"), help="estimate_kcore_prior.py 결과")
ap.add_argument("--out", default=None, help="제출 CSV 폴더 (기본: submissions/)")
ap.add_argument("--betas", type=float, nargs="+", default=[0.5])
ap.add_argument("--third", choices=["rank"], default=None, help="rank: 주 시스템 B의 순위 학습 XGBoost + MLP 점수를 쓴다")
ap.add_argument("--tag", default="A", help="파일 이름에 쓰는 시스템 표시")
ap.add_argument("--save-ranks", action="store_true")
ap.add_argument("--pair", nargs="+", default=None, help="함께 순위 평균할 다른 시스템의 상위 100 순위 pkl")
ap.add_argument("--pair-tag", default="B", help="순위 평균판 파일 이름에 붙일 표시")
ap.add_argument("--w3", type=float, default=0.9, help="리뷰 선호 시스템 비중")
a = ap.parse_args()
SYS = Path(a.system_dir).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "공통모듈"))
sys.path.insert(0, str(SYS))
import multifold_training as MF  # noqa: E402
import ranker as R  # noqa: E402
import pipeline_config as C  # noqa: E402
from base_features import log  # noqa: E402

from src.config import SUBMISSION_DIR  # noqa: E402
from src.data import load_test_users, load_train  # noqa: E402

K, KK, W3, MISS3, MISS13 = 20, 60, a.w3, 30, 700

# ── 1) 시스템 점수 재현 (5단계 step5_blend_predict.py와 같은 혼합)
wm = json.loads((C.OUT / "decision.json").read_text())["w_mlp"]
if a.third == "rank":
    wm = json.loads((C.OUT / "rank_decision.json").read_text())["w_mlp"]
    cal = json.loads((C.OUT / "rank_calib.json").read_text())


def load(name):
    X = pd.read_pickle(C.OUT / f"{name}.pkl")
    if a.third == "rank":
        f = pd.read_pickle(C.OUT / f"{name}_rank.pkl")
        assert np.array_equal(X.index.to_numpy(), f.index.to_numpy()), f"순위 학습 점수 행이 다름: {name}"
        X["rank"] = 1 / (1 + np.exp(-(cal["a"] * f["margin"].to_numpy(np.float64) + cal["b"])))
    return X


def b(X):
    if a.third == "rank":
        p = ((1 - wm) * X["rank"].to_numpy(np.float64) + wm * X["mlp"].to_numpy(np.float64)).astype(np.float32)
    else:
        p = MF.blend(X, 0.0, wm).to_numpy()
    return pd.DataFrame({"pred": p, "old": X["old"].to_numpy()}, index=X.index)


Qb = b(load("pred_Q"))
Pb = R._avg_subsamples([b(load(f"pred_P{s}")) for s in C.P_SUBS], len(C.P_SUBS))
mix = R._blend(Qb, Pb, 0.5)
del Qb, Pb
key = mix.index.to_numpy()
u, i, sc = key // 100000, key % 100000, mix["pred"].to_numpy().astype(np.float64)
del mix
log(f"{SYS.name}: test 후보 {len(u):,}행, 신경망 비중 {wm}" + (" (순위 학습 XGBoost + MLP)" if a.third else ""))

# ── 2) 15-core 배율 b(c)
tr = load_train()
cnt = np.bincount(tr.item_id.to_numpy(), minlength=19547)
seen = tr.groupby("user_id")["item_id"].apply(set).to_dict()
E = np.load(a.et)
bc = np.ones(cnt.max() + 1)
ratio = E[:, 1] / E[:, 2]
bc[1:len(ratio) + 1] = ratio
bc[31:] = float(np.mean(ratio[29:120]))  # c > 30: 추정 잡음 → 평균값 (약 0.95)
mult = bc[cnt[i]]


def ranks_of(score):
    o = np.lexsort((-score, u))
    uo, io = u[o], i[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    r = np.arange(len(uo)) - np.repeat(first, np.diff(np.r_[first, len(uo)])) + 1
    keep = r <= 100
    out = {}
    for uu, ii, rr in zip(uo[keep].tolist(), io[keep].tolist(), r[keep].tolist()):
        out.setdefault(uu, {})[ii] = rr
    return out


base = ranks_of(sc)
old = pd.read_pickle(C.OUT / "v13_ranks100.pkl")  # 5단계가 저장한 보정 전 상위 100 순위
if a.third:
    ov = np.mean([len(set(sorted(base[x], key=base[x].get)[:K]) & set(sorted(old[x], key=old[x].get)[:K])) / K
                  for x in list(old)[:2000]])
    log(f"순위 학습 랭커 점수: 앞 2,000명 상위 20이 5단계(이진 XGBoost + MLP) 결과와 겹치는 비율 {ov:.1%}")
else:
    same = np.mean([base[x] == old[x] for x in list(old)[:2000]])
    log(f"재현 확인: 앞 2,000명 상위 100 순위가 5단계 결과와 일치하는 비율 {same:.1%}")
    assert same > 0.99, "5단계 점수 재현 실패"

v3 = pd.read_csv(a.v3)
v3l = {int(x): [int(t) for t in str(s).split()] for x, s in zip(v3.user_id, v3.item_id)}
tu = [int(x) for x in load_test_users()]


def ens(d13):
    """리뷰 선호 시스템과 RRF 결합 → 사용자별 20개."""
    recs = {}
    for x in tu:
        d = d13[x]
        top13 = sorted(d, key=d.get)[:K]
        r3 = {it: k + 1 for k, it in enumerate(v3l[x])}
        cand = set(r3) | set(top13)
        s = {it: W3 / (KK + r3.get(it, MISS3)) + 1.0 / (KK + d.get(it, MISS13)) for it in cand}
        recs[x] = sorted(cand, key=lambda it: (-s[it], r3.get(it, MISS3)))[:K]
    return recs


class SafeUnpickler(pickle.Unpickler):
    """순위 파일은 {user: {item: rank}} 기본 자료형만 담는다. 그 밖의 객체는 막는다."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


others = []
for pth in a.pair or []:
    with open(pth, "rb") as f:
        others.append(SafeUnpickler(f).load())


def avg_ranks(rs):
    """Σ 1/(60 + 순위), 상위 100 밖은 700, 동점은 순위 합 → 상품 번호."""
    out = {}
    for x in tu:
        cand = set().union(*(r[x] for r in rs))
        s = {it: sum(1.0 / (KK + r[x].get(it, MISS13)) for r in rs) for it in cand}
        order = sorted(cand, key=lambda it: (-s[it], sum(r[x].get(it, MISS13) for r in rs), it))
        out[x] = {it: k + 1 for k, it in enumerate(order)}
    return out


def save(recs, name):
    assert all(len(v) == K and len(set(v)) == K and not (set(v) & seen.get(x, set())) for x, v in recs.items())
    p = out_dir / name
    pd.DataFrame({"user_id": tu, "item_id": [" ".join(map(str, recs[x])) for x in tu]}).to_csv(p, index=False)
    log(f"   저장 {p}")


out_dir = Path(a.out) if a.out else SUBMISSION_DIR
out_dir.mkdir(parents=True, exist_ok=True)
for beta in a.betas:
    rk = ranks_of(sc * mult ** beta)  # 2) 15-core 보정 → 3) 상위 100 순위
    if a.save_ranks:
        pd.to_pickle(rk, C.OUT / f"{a.tag}_kcore_b{beta:g}_ranks100.pkl")
        log(f"   순위 저장 {C.OUT / f'{a.tag}_kcore_b{beta:g}_ranks100.pkl'}")
    stamp = datetime.now().strftime("%m%d_%H%M")
    save(ens(rk), f"{stamp}_{a.tag}_kcore_b{beta:g}_ens_v3w{a.w3:g}_rrf60.csv")  # 시스템 하나 + 리뷰 선호
    if others:  # 순위 평균 + 리뷰 선호 (최종 제출 방식)
        save(ens(avg_ranks([rk, *others])), f"{stamp}_{a.tag}_{a.pair_tag}_kcore_b{beta:g}_ens_v3w{a.w3:g}_rrf60.csv")
log("끝")
