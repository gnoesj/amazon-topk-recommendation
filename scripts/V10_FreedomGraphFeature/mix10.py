"""[V10] 혼합·제출 파일 — final10.py가 만든 V10 예측 캐시(FREEDOM 랭커)와 V9 예측 캐시(나머지 랭커)를 합쳐 섞는다 — 담당: kwonyeonghun (권영훈)

새 프로세스에서 실행해야 메모리가 넉넉하다 (final10.py docstring 참고). 결정(랭커 조합·비중)은 V10_local/decision.json.
  혼합 = (1 − 신경망 비중)·((1 − CatBoost 비중)·XGBoost + CatBoost 비중·CatBoost) + 신경망 비중·신경망  (Q·서브샘플마다)
  P = 서브샘플 8개 평균 (후보가 아니면 0점), 최종 = 0.5·Q + 0.5·P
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

DL = OUTPUT_DIR / "V10_local"
P_SUBS = list(range(16, 24))


def main():
    t0 = time.time()
    dec = json.loads((DL / "decision.json").read_text())
    if not dec["go"]:
        log("로컬 교차 평가가 V9보다 높지 않아 제출 파일을 만들지 않음")
        return
    kinds = [k for k in ("xgb", "cat", "mlp") if dec[k] == "F" and not (k == "cat" and dec["w_cat"] == 0)]
    wc, wm = dec["w_cat"], dec["w_mlp"]
    log(f"FREEDOM 특징 랭커 {kinds} (나머지는 V9 예측), 비중 CatBoost {wc}, 신경망 {wm}")

    def merged(v9, v10):
        assert len(v9) == len(v10), (len(v9), len(v10))
        X = v9.join(v10, how="inner")
        assert len(X) == len(v9)
        for k in kinds:
            X[k] = X[k + "F"]
        return X

    def b(X):
        return pd.DataFrame({"pred": MF.blend(X, wc, wm).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

    Qb = b(merged(pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V9_Q_raw.pkl"), pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_V10_Q_raw.pkl")))
    Pbs = [b(merged(pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_V9_P{s}_raw.pkl"),
                    pd.read_pickle(OUTPUT_DIR / f"kwonyeonghun_V10_P{s}_raw.pkl"))) for s in P_SUBS]
    Pb = R._avg_subsamples(Pbs, len(Pbs))
    del Pbs
    mix = R._blend(Qb, Pb, 0.5)

    def share(X):
        k = X.index.to_numpy()
        return R._share_old(k // 100000, X["pred"].to_numpy(), X["old"].to_numpy()) * 100

    tag = "".join(k[0] for k in kinds)  # 예: "xm" = XGBoost·신경망이 FREEDOM
    nm = f"kwonyeonghun_V10_freedom{tag}_cat{wc:g}_mlp{wm:g}_w0.5_raw"
    log(f"test top-20 새 출처: Q {share(Qb):.2f}%, P {share(Pb):.2f}%, 최종 {share(mix):.2f}% → {nm}")
    u, i = mix.index.to_numpy() // 100000, mix.index.to_numpy() % 100000
    save_submission(R.top_k(u, i, mix["pred"].to_numpy()), load_test_users(), nm, seen=user_item_sets(load_train()))
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
