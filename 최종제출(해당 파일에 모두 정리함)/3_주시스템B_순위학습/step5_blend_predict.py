"""[주 시스템 B = A(V13) 코드 + [V14] 변경, 5단계] 혼합·제출 파일 — 담당: kwonyeonghun (권영훈)

  혼합 = (1 − w)·XGBoost + w·신경망 (w = decision.json의 w_mlp), Q·서브샘플마다
  P = 서브샘플 8개 평균 (후보가 아니면 0점), 최종 = 0.5·Q + 0.5·P  (V8~V12와 같음)
제출 파일: <저장소>/submissions/MMDD_HHMM_kwonyeonghun_V13_frrcand_mlp{w}_w0.5.csv
팀 앙상블용으로 유저별 상위 100 순위도 저장: outputs/V14/v13_ranks100.pkl (4_15core보정과결합/rescore_and_combine.py가 재현 확인에 씀)
스모크 테스트에서는 일부 유저뿐이라 제출 형식 검사를 건너뛰고 outputs/V14_smoke/smoke_submission.csv로 저장.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as C  # noqa: E402
import multifold_training as MF  # noqa: E402
import ranker as R  # noqa: E402
from base_features import log  # noqa: E402

from src.config import K  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402


def main():
    t0 = time.time()
    dec = json.loads((C.OUT / "decision.json").read_text())
    if not dec["go"] and os.environ.get("V13_FORCE") != "1":
        log("로컬 결정이 go가 아니라 제출 파일을 만들지 않음 (강제: V13_FORCE=1)")
        return
    wm = dec["w_mlp"]

    def b(X):
        return pd.DataFrame({"pred": MF.blend(X, 0.0, wm).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

    Qb = b(pd.read_pickle(C.OUT / "pred_Q.pkl"))
    Pb = R._avg_subsamples([b(pd.read_pickle(C.OUT / f"pred_P{s}.pkl")) for s in C.P_SUBS], len(C.P_SUBS))
    mix = R._blend(Qb, Pb, 0.5)
    key = mix.index.to_numpy()
    u, i, sc = key // 100000, key % 100000, mix["pred"].to_numpy()
    k = mix.index.to_numpy()
    share = R._share_old(k // 100000, mix["pred"].to_numpy(), mix["old"].to_numpy()) * 100
    o = np.lexsort((-sc, u))
    uo, io = u[o], i[o]
    first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
    r = np.arange(len(uo)) - np.repeat(first, np.diff(np.r_[first, len(uo)])) + 1
    keep = r <= 100
    ranks = {}
    for uu, ii, rr in zip(uo[keep], io[keep], r[keep]):
        ranks.setdefault(int(uu), {})[int(ii)] = int(rr)
    pd.to_pickle(ranks, C.OUT / "v13_ranks100.pkl")
    recs = R.top_k(u, i, sc)
    nm = f"kwonyeonghun_V14_fra100_mlp{wm:g}_w0.5"  # [V14]
    log(f"신경망 비중 {wm}, test top-20 중 기존 주요 출처(rp3·ease·순서) 밖 {share:.2f}% → {nm}")
    if C.SMOKE:
        rows = [(a, " ".join(map(str, recs[a][:K]))) for a in sorted(recs)]
        pd.DataFrame(rows, columns=["user_id", "item_id"]).to_csv(C.OUT / "smoke_submission.csv", index=False)
        log(f"스모크: {len(rows)}명 추천 저장 (형식 검사 생략) → {C.OUT / 'smoke_submission.csv'}")
    else:
        save_submission(recs, load_test_users(), nm, seen=user_item_sets(load_train()))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
