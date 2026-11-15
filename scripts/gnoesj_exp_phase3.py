"""실험 3단계 (조합 + 유의성 검정) — 담당: gnoesj (최재성)

1·2단계에서 하나씩은 노이즈 이내였던 변경을 합쳐 보고, v4 기준과 paired bootstrap으로 비교한다.
  - 시드 노이즈: 같은 설정을 LightGBM 시드만 바꿔 학습 → 시드만으로 생기는 차이 크기
  - B 전부(iALS, EASE1k·P3, 아이템 전이, 최근 메타), B 전부 − 전이
  - A3 1위 설정(leaves 31, min_child 300, ff 0.9, L2 10)
  - 시드 3개 평균(제출 때 실제로 쓰는 방식)
95% CI 하한 > 0 인 구성 중 가장 좋은 것으로 제출 파일 생성.

    python scripts/gnoesj_exp_phase3.py
"""
import numpy as np
from gnoesj_exp_harness import Bench, log
from gnoesj_exp_phase2 import G, add

A3_BEST = dict(num_leaves=31, min_child_samples=300, feature_fraction=0.9, lambda_l2=10.0, learning_rate=0.03)


def main():
    B = Bench(add)
    new = sum(G.values(), [])
    base = [c for c in B.base if c not in new]
    no_trn = [c for c in base + new if c not in G["B5 아이템 전이"]]

    def seeds(name, feats, params=None, n=3):
        rs = [B.run(f"{name} (시드 {42 + k})", feats, {**(params or {}), "seed": 42 + k}) for k in range(n)]
        pred = np.mean([r["pred"] for r in rs], axis=0)
        return rs, pred

    r0s, p0 = seeds("v4 기준", base)
    B.compare(r0s[0]["pred"], r0s[1]["pred"], "시드 노이즈: v4 시드42 vs 시드43")
    configs = {
        "B 전부": (base + new, None),
        "B 전부 − 전이": (no_trn, None),
        "v4 + A3 1위": (base, A3_BEST),
        "B 전부 + A3 1위": (base + new, A3_BEST),
    }
    out = {}
    for name, (feats, params) in configs.items():
        rs, p = seeds(name, feats, params)
        diff, lo, hi = B.compare(p0, p, f"{name} vs v4 (시드 3개 평균끼리)")
        out[name] = (lo, diff, rs, p)

    ok = {k: v for k, v in out.items() if v[0] > 0}
    if not ok:
        log("CI 하한 > 0 인 구성 없음 → 제출 파일 만들지 않음")
        return
    name = max(ok, key=lambda k: ok[k][1])
    log(f"제출 구성: {name} (차이 {ok[name][1]:+.5f}, CI 하한 {ok[name][0]:+.5f})")
    tag = {"B 전부": "ball", "B 전부 − 전이": "ball-trn", "v4 + A3 1위": "a3", "B 전부 + A3 1위": "ball_a3"}[name]
    B.make_submission(f"gnoesj_exp_p3_{tag}", [ok[name][2][0]], n_seeds=3)


if __name__ == "__main__":
    main()
