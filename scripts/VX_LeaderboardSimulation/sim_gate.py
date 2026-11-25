"""[V9 관문] 가짜 리더보드에서 두 가지를 잰다 — 담당: kwonyeonghun (권영훈)

(1) 재현 검증: 같은 모델에 분위 매핑(Q)을 적용한 효과가 실제 리더보드처럼 나오는가
      실제: V2 그대로 0.07872 → 분위 매핑 0.08029 (+2.0%), V3 분위 매핑 0.08025 → +서브샘플 평균 0.08060 (+0.44%)
      top-20 중 새 출처 비율: 검증 21.7% → 제출 그대로 15.5% → 분위 매핑 17.6%
(2) 불일치 비용: 배포 조건(보이는 이력 V 전체로 만든 feature + 가짜 test 라벨)에서 직접 학습한 랭커(상한)와
      지금 방식(안쪽 fold로 학습 → 배포 조건에 적용)의 차이, 그리고 안쪽 fold를 20% 숨겨 비율을 맞춘 학습의 효과

유저: 가짜 test 유저를 A/B로 반 나눔. 학습은 A 유저만. B 유저는 다시 B1(1/3, 상한 모델의 조기 종료용)과 B2(2/3, 평가)로 나눔.
안쪽 fold 랭커의 조기 종료는 지금처럼 자기 조건(안쪽 fold 1의 B 유저)으로 한다 → 가짜 test 라벨은 평가에만 쓰인다.
랭커는 XGBoost만 (V8과 같은 설정: 오답 20% 표본 + 확률 보정, 시드 2개 평균).
"""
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
from features import BIT  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sim_features import path as fpath, sim_split  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402

D = OUTPUT_DIR / "V9sim_gate"
INNER = (1, 2, 3)
SEEDS = (42, 43)
OLD_BIT = BIT["rp3_150"] | BIT["ease_150"] | BIT["ord_30"]


def split_file(base, users_a, tag_a, tag_b, drop_base=True):
    """base를 users_a / 나머지로 나눠 저장 (최초 1회). drop_base면 원본은 지워 디스크를 아낌."""
    pa, pb = base.with_name(base.stem + f"_{tag_a}.pkl"), base.with_name(base.stem + f"_{tag_b}.pkl")
    if not (pa.exists() and pb.exists()):
        F = pd.read_pickle(base)
        m = np.isin(F["user_id"].to_numpy(), users_a)
        pd.to_pickle(F[m].reset_index(drop=True), pa)
        pd.to_pickle(F[~m].reset_index(drop=True), pb)
        del F
        if drop_base:
            base.unlink()
    return pa, pb


def xgb_pred(mdir, F, feats, chunk=2_000_000):
    import xgboost as xgb

    ms = []
    for s in SEEDS:
        m = xgb.Booster()
        m.load_model(mdir / f"xgb_s{s}.json")
        ms.append((m, int((mdir / f"xgb_s{s}.trees").read_text())))
    out = np.zeros(len(F), np.float64)
    for a in range(0, len(F), chunk):
        d = xgb.DMatrix(F.iloc[a:a + chunk][feats].to_numpy(np.float32), feature_names=list(feats))
        for m, nt in ms:
            out[a:a + chunk] += MF.calibrate(m.predict(d, iteration_range=(0, nt)), MF.NEG_RATE)
    return (out / len(ms)).astype(np.float32)


def main():
    D.mkdir(exist_ok=True)
    t0 = time.time()
    _, H = sim_split()
    gt = gt_from_df(H)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    B1 = np.random.default_rng(1).choice(B, len(B) // 3, replace=False)
    B2 = np.array(sorted(set(B.tolist()) - set(B1.tolist())))
    den = np.array([min(len(gt[u]), K) for u in B2], np.float64)
    log(f"가짜 test: 유저 {len(users):,}, 정답 {len(H):,} | 학습 A {len(A):,} · 조기 종료 B1 {len(B1):,} · 평가 B2 {len(B2):,}")

    # 파일 준비: 배포 fold → A / B → B1 / B2, 안쪽 fold → A / B
    dA, dB = split_file(fpath(), A, "A", "B")
    dB1, dB2 = split_file(dB, B1, "B1", "B2", drop_base=False)  # dB는 남겨 둠 (다시 실행할 때 배포 fold 확인용)
    inner = {r: [split_file(fpath(k, r), A, "A", "B") for k in INNER] for r in (0.1, 0.2)}
    log(f"절반 파일 준비 ({time.time() - t0:.0f}s)")

    # 학습 (이미 있으면 건너뜀). feature는 V8과 같은 raw
    feats = R.feats_of(pd.read_pickle(MF.sub_file(dA)).iloc[:5], "raw")
    variants = {  # 이름: (학습 파일, 조기 종료 파일)
        "i10_f3": ([MF.sub_file(a) for a, _ in inner[0.1]], MF.sub_file(inner[0.1][0][1])),
        "i10_f1": ([MF.sub_file(inner[0.1][0][0])], MF.sub_file(inner[0.1][0][1])),
        "i20_f3": ([MF.sub_file(a) for a, _ in inner[0.2]], MF.sub_file(inner[0.2][0][1])),
        "oracle": ([MF.sub_file(dA)], MF.sub_file(dB1)),
    }
    for name, (paths, dva) in variants.items():
        mdir = D / name
        mdir.mkdir(exist_ok=True)
        log(f"[{name}] 학습 파일 {len(paths)}개")
        MF.train_xgb(mdir, paths, feats, SEEDS, dva)
    log(f"학습 완료 ({time.time() - t0:.0f}s)")

    # 평가 대상: 배포 fold의 B2 유저 (보이는 이력 V 전체로 만든 feature)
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

    res, fr = {}, {}
    OB = R.load(dB2)
    log(f"평가 행 {len(OB):,} (B2 유저, 후보 안 정답 {int(OB['y'].sum()):,} / 전체 정답 {int(den.sum()):,} 중 top-20 분모)")
    for name in variants:
        fr[f"{name}:raw"] = frame(OB, xgb_pred(D / name, OB, feats))
    del OB
    qcols = [c for c in feats if not c.startswith(("r_", "z_"))]
    for r, name_list in ((0.1, ("i10_f3", "i10_f1")), (0.2, ("i20_f3",))):
        OBq = R.load(dB2)
        ref = pd.read_pickle(inner[r][0][1]).sample(1_500_000, random_state=0)  # 분위 기준: 학습 조건 후보
        R.qmap(OBq, ref, qcols)
        del ref
        for name in name_list:
            fr[f"{name}:Q"] = frame(OBq, xgb_pred(D / name, OBq, feats))
        del OBq

    # P: 안쪽 fold(학습 조건 feature)의 B2 유저 후보를 같은 랭커로 예측 → fold 평균 (후보가 아니면 0) → 0.5·Q + 0.5·P
    for r, name in ((0.1, "i10_f3"), (0.2, "i20_f3")):
        Ps = []
        for _, b in inner[r]:
            F = R.load(b)
            F = F[np.isin(F["user_id"].to_numpy(), B2) & (F["y"].to_numpy() == 0)]  # 안쪽 정답은 V에 있는 아이템 → 이미 본 것
            Ps.append(frame(F, xgb_pred(D / name, F, feats)))
            del F
        fr[f"{name}:P"] = R._avg_subsamples(Ps, len(Ps))
        fr[f"{name}:mix"] = R._blend(fr[f"{name}:Q"], fr[f"{name}:P"], 0.5)

    log("== 가짜 리더보드 Recall@20 (B2 유저) | top-20 중 새 출처 비율")
    for k, X in fr.items():
        res[k] = hits(X)
        log(f"  {k:12s} {res[k].sum() / den.sum():.5f} | 새 출처 {share(X):5.2f}%")
    np.savez(D / "hits.npz", B2=B2, den=den, **{k.replace(":", "_"): v for k, v in res.items()})

    log("== (1) 재현 검증: 실제 리더보드 분위 매핑 +2.0% (0.07872→0.08029), 서브샘플 혼합 +0.44%")
    R.paired("i10_f3 분위 매핑 − 그대로", res["i10_f3:Q"], res["i10_f3:raw"], den)
    R.paired("i10_f3 혼합(0.5Q+0.5P) − 분위 매핑", res["i10_f3:mix"], res["i10_f3:Q"], den)
    R.paired("i10_f1 분위 매핑 − 그대로", res["i10_f1:Q"], res["i10_f1:raw"], den)
    log("== (2) 불일치 비용: 기준 = 지금 방식(i10_f3 혼합)")
    for k in ("oracle:raw", "i20_f3:raw", "i20_f3:Q", "i20_f3:mix"):
        R.paired(f"{k} − i10_f3:mix", res[k], res["i10_f3:mix"], den)
    R.paired("oracle:raw − i10_f3:raw", res["oracle:raw"], res["i10_f3:raw"], den)
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
