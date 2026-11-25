"""[V9 관문 진단] 가짜 리더보드가 실제 리더보드의 '분위 매핑 +2.0%'를 재현하지 못한 이유 찾기.

같은 랭커(가짜 리더보드 i10_f3, XGBoost 시드 2개)를 네 조건의 후보에 그대로 적용해
top-20 구성(출처별 비율)과 주요 feature 분포를 비교한다.
  가짜-학습: 안쪽 fold 1 B 유저 (보이는 이력 = V의 90%)      가짜-배포: 배포 fold B2 유저 (V 전체)
  실제-검증: fold 42 B 유저 (train의 90%)                      실제-test: 제출 fold B 유저 (train 전체)
가짜는 배포/학습 비율, 실제는 test/검증 비율이 같은 방향으로 움직여야 재현된 것.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "V8_MultiFold16_RankerBlend"))
sys.path.insert(0, str(HERE))

import ranker as R  # noqa: E402
from features import BIT  # noqa: E402
from sim_gate import D, xgb_pred  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402

FILES = {
    "가짜-학습": OUTPUT_DIR / "kwonyeonghun_F9S777_d_r10_i1_B.pkl",
    "가짜-배포": OUTPUT_DIR / "kwonyeonghun_F9S777_d_B_B2.pkl",
    "실제-검증": OUTPUT_DIR / "kwonyeonghun_F9_o42_B.pkl",
    "실제-test": OUTPUT_DIR / "kwonyeonghun_F9_test_B.pkl",
}
COLS = ["s_rp3", "s_ease", "s_gfcf", "s_bpr", "s_ials", "s_vae", "s_uknn", "s_sd", "ord_cnt3", "ord_cnt10", "ord_cnt30",
        "ord_w30", "s_st", "mx_st", "d_w7", "i_pop", "u_n", "dt_last", "i_cnt_last90"]
SRC = {"rp3_150": BIT["rp3_150"], "ease_150": BIT["ease_150"], "ord_30": BIT["ord_30"], "sd_50": BIT["sd_50"],
       "uknn_50": BIT["uknn_50"], "vae_50": BIT["vae_50"], "st_50": BIT["st_50"], "gfcf_50": BIT["gfcf_50"]}
OLD = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]


def main():
    feats = R.feats_of(pd.read_pickle(OUTPUT_DIR / "kwonyeonghun_F9S777_d_Asub20.pkl").iloc[:5], "raw")
    stats, comp = {}, {}
    for name, p in FILES.items():
        F = R.load(p)
        pred = xgb_pred(D / "i10_f3", F, feats)
        u = F["user_id"].to_numpy()
        o = np.lexsort((-pred, u))
        uo = u[o]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        top = o[(np.arange(len(uo)) - np.repeat(first, np.diff(np.r_[first, len(uo)]))) < K]
        src = F["src"].to_numpy()
        c = {"새 출처": np.mean((src[top] & OLD) == 0)}
        c.update({k: np.mean((src[top] & b) != 0) for k, b in SRC.items()})
        if "y" in F.columns:
            c["top-20 정답률"] = F["y"].to_numpy()[top].mean()
        comp[name] = c
        stats[name] = {k: (np.nanmedian(F[k].to_numpy()), np.nanmedian(F[k].to_numpy()[top])) for k in COLS}
        print(f"{name}: 유저 {len(first):,}, 후보 {len(F):,}, 유저당 {len(F) / len(first):.0f}", flush=True)
        del F, pred

    names = list(FILES)
    print("\n== top-20 구성 (같은 랭커). 출처 비율은 겹침 포함")
    print(f"{'':14s}" + "".join(f"{n:>11s}" for n in names))
    for k in comp[names[0]]:
        print(f"{k:14s}" + "".join(f"{comp[n].get(k, np.nan) * 100:10.2f}%" for n in names))
    print("\n== feature 중앙값: 후보 전체 [top-20]. 비율 = 배포/학습 (가짜), test/검증 (실제)")
    print(f"{'':14s}{'가짜 학습':>16s}{'가짜 배포':>16s}{'비율':>12s}{'실제 검증':>16s}{'실제 test':>16s}{'비율':>12s}")
    for k in COLS:
        a, b, cc, d = (stats[n][k] for n in names)
        def r(x, y):
            return f"{x[0] / y[0]:5.2f}[{x[1] / y[1]:5.2f}]" if y[0] and y[1] else f"{'-':>12s}"
        print(f"{k:14s}{a[0]:8.3g}[{a[1]:6.3g}]{b[0]:8.3g}[{b[1]:6.3g}]{r(b, a):>12s}"
              f"{cc[0]:8.3g}[{cc[1]:6.3g}]{d[0]:8.3g}[{d[1]:6.3g}]{r(d, cc):>12s}")


if __name__ == "__main__":
    main()
