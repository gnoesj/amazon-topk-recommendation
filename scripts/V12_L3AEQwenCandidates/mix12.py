"""[V12 4단계] 혼합·제출 파일 — final12.py의 Q·P 예측 캐시를 V12_local/decision.json의 비중으로 섞는다 — 담당: kwonyeonghun (권영훈)

  혼합 = (1 − 신경망 비중)·((1 − CatBoost 비중)·XGBoost + CatBoost 비중·CatBoost) + 신경망 비중·신경망  (Q·서브샘플마다)
  P = 서브샘플 8개 평균 (후보가 아니면 0점), 최종 = 0.5·Q + 0.5·P  (V8~V10과 같음)
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multifold as MF  # noqa: E402
import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.submission import save_submission  # noqa: E402

DL = OUTPUT_DIR / "V12_local"
P_SUBS = list(range(16, 24))


def main():
    t0 = time.time()
    dec = json.loads((DL / "decision.json").read_text())
    if not dec["go"]:
        log("로컬 교차 평가가 V10보다 높지 않아 제출 파일을 만들지 않음 (미리 정한 규칙)")
        return
    wc, wm = dec["w_cat"], dec["w_mlp"]
    log(f"V12 비중: CatBoost {wc} ({dec['cat']}), 신경망 {wm}")

    def b(X):
        return pd.DataFrame({"pred": MF.blend(X, wc, wm).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

    Qb = b(pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V12_Q.pkl"))
    Pb = R._avg_subsamples([b(pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_V12_P{s}.pkl")) for s in P_SUBS], len(P_SUBS))
    mix = R._blend(Qb, Pb, 0.5)

    def share(X):
        k = X.index.to_numpy()
        return R._share_old(k // 100000, X["pred"].to_numpy(), X["old"].to_numpy()) * 100

    nm = f"kwonyeonghun_V12_l3qcand_{dec['cat']}{wc:g}_mlp{wm:g}_w0.5"
    log(f"test top-20 새 출처(rp3·ease·순서 밖): Q {share(Qb):.2f}%, P {share(Pb):.2f}%, 최종 {share(mix):.2f}% → {nm}")
    u, i = mix.index.to_numpy() // 100000, mix.index.to_numpy() % 100000
    save_submission(R.top_k(u, i, mix["pred"].to_numpy()), load_test_users(), nm, seen=user_item_sets(load_train()))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
