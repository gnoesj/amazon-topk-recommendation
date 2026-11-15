"""2단계 랭커 (후보 생성 → LightGBM 재정렬) — 담당: gnoesj (최재성)

강의 연결: L13 Hybrid / L15 BellKor 블렌딩 — 여러 추천기 점수 + 콘텐츠(L12) 신호를
           학습된 모델로 결합한다.

절차
  [검증] train → (tr, va) 분할(SEED=42) → tr로 후보·feature 생성 → va로 정답 라벨
         → val 유저를 반반(A/B) 나눠 A로 랭커 학습, B에서 Recall@20 측정 (RP3beta 단독과 비교)
         → --extra-seeds: 다른 시드로 분할한 fold를 추가로 만들어 학습 데이터를 늘림 (A 유저만 사용)
  [제출] 모든 fold·모든 유저로 랭커 재학습 → 전체 train으로 후보·feature 생성 → test 예측 → 제출 파일

    python scripts/gnoesj_ranker.py --no-submit                  # 검증만
    python scripts/gnoesj_ranker.py --extra-seeds 1 2            # fold 추가 + 제출 파일 생성
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
from gnoesj_features import FeatureBuilder, load_meta_arrays, load_st_embeddings, log  # noqa: E402

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

DROP = {"user_id", "item_id", "y", "pred"}
# v2: 텍스트 임베딩 / v3: + BPR-MF, CLIP / v4: + Ordering Artifact(ord_*) feature·후보 (feature가 바뀌면 올려서 캐시 분리)
# v5: + iALS·EASE1k·P3·아이템 전이·최근 메타 feature(15단계), BPR·텍스트 top-N 후보 추가(16단계 B1)
VERSIONS = {"v4": dict(extra=False, cand_extra=None),
            "v5": dict(extra=True, cand_extra={"s_bpr": 50, "s_lsa": 50, "s_st": 50})}
VERSION = "v4"  # --version 으로 바꿈
CLIP_PATH = OUTPUT_DIR / "gnoesj_item_clip.npy"
# 목적함수 비교(검증 B 유저): lambdarank 0.0565 / xendcg 0.0548 / binary 0.0577 → binary 사용
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63, min_child_samples=300,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42, num_threads=8)


def top_k(F: pd.DataFrame, score_col: str, k=K) -> dict[int, list[int]]:
    F = F.sort_values(["user_id", score_col], ascending=[True, False])
    return F.groupby("user_id", sort=False)["item_id"].apply(lambda s: s.to_numpy()[:k].tolist()).to_dict()


def with_pos(F):
    """정답이 후보에 하나도 없는 유저는 학습에 쓸모없음."""
    return F[F.groupby("user_id")["y"].transform("max") > 0]


def label(F, va):
    pairs = set(zip(va["user_id"].to_numpy(), va["item_id"].to_numpy()))
    F["y"] = np.fromiter((p in pairs for p in zip(F["user_id"].to_numpy(), F["item_id"].to_numpy())),
                         dtype=np.int8, count=len(F))
    return F


def build_fold(train, M, seed, n_cand, only_pos):
    cache = OUTPUT_DIR / f"gnoesj_F_s{seed}_c{n_cand}_{VERSION}.pkl"
    if cache.exists():
        log(f"fold seed={seed}: 캐시 불러옴")
        return pd.read_pickle(cache)
    log(f"fold seed={seed}: FeatureBuilder")
    tr, va = split_per_user(train, seed=seed)
    cfg = VERSIONS[VERSION]
    fb = FeatureBuilder(tr, M, extra=cfg["extra"])
    F = label(fb.build(np.sort(va["user_id"].unique()), n_cand=n_cand, cand_extra=cfg["cand_extra"]), va)
    del fb
    if only_pos:
        F = with_pos(F)
    pd.to_pickle(F, cache)
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cand", type=int, default=150)
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[])
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--n-models", type=int, default=3, help="제출용 랭커 시드 앙상블 개수")
    ap.add_argument("--drop", nargs="*", default=["clip"],
                    help="이름에 이 토큰이 들어간 feature 제외 (ablation: CLIP은 BPR과 함께일 때 이득 없음 0.0604→0.0613)")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--version", default="v4", choices=list(VERSIONS))
    ap.add_argument("--params", default="{}", help='PARAMS 덮어쓰기 JSON, 예: \'{"num_leaves": 31}\'')
    ap.add_argument("--compare", default=None, help="이 버전의 B 유저 적중 수와 paired bootstrap 비교 (예: v4)")
    args = ap.parse_args()
    global VERSION
    VERSION = args.version
    import json
    PARAMS.update(json.loads(args.params))

    train = load_train()
    M = load_meta_arrays()
    M["st"] = load_st_embeddings()
    if CLIP_PATH.exists():
        M["clip"] = np.load(CLIP_PATH)  # scripts/gnoesj_images.py embed

    # ───────── 검증 단계 ─────────
    _, va = split_per_user(train, seed=SEED)
    gt = gt_from_df(va)
    F = build_fold(train, M, SEED, args.n_cand, only_pos=False)
    feats = [c for c in F.columns if c not in DROP and not set(c.split("_")) & set(args.drop)]
    denom = sum(min(len(g), K) for g in gt.values())
    log(f"후보 {len(F):,}행 (유저당 {len(F) / len(gt):.0f}개), feature {len(feats)}개, "
        f"후보 recall 상한 = {F['y'].sum() / denom:.4f}")
    extra = [build_fold(train, M, s, args.n_cand, only_pos=True) for s in args.extra_seeds]

    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    is_a = np.isin(F["user_id"].to_numpy(), A)
    FB = F[~is_a]
    gtB = {u: gt[u] for u in FB["user_id"].unique()}
    trainA = pd.concat([with_pos(F[is_a])] + [E[np.isin(E["user_id"].to_numpy(), A)] for E in extra])
    validB = with_pos(FB)
    log(f"랭커 학습: {len(trainA):,}행 (정답 {trainA['y'].sum():,}개, fold {1 + len(extra)}개)")

    t = time.time()
    model = lgb.train(PARAMS, lgb.Dataset(trainA[feats], trainA["y"]), num_boost_round=args.rounds,
                      valid_sets=[lgb.Dataset(validB[feats], validB["y"])],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(200)])
    best_it = model.best_iteration
    log(f"랭커 학습 완료: best_iteration={best_it} ({time.time() - t:.0f}s)")

    FB = FB.assign(pred=model.predict(FB[feats], num_iteration=best_it))
    res = {name: recall_at_k(top_k(FB, col), gtB) for name, col in
           [("RP3b", "s_rp3"), ("EASE", "s_ease"), ("BPR", "s_bpr"), ("텍스트(st)", "s_st"),
            ("이미지(clip)", "s_clip"), ("블록이웃(ord)", "ord_w30"), ("랭커", "pred")] if col in FB}
    log(f"[B 유저 {len(gtB):,}명] Recall@20  " + "  ".join(f"{k}={v:.5f}" for k, v in res.items())
        + f"  (랭커 vs RP3b {res['랭커'] / res['RP3b'] - 1:+.1%})")

    # 유저별 적중 수 저장 → 버전 간 paired bootstrap 비교 (같은 B 유저)
    recB = top_k(FB, "pred")
    usB = sorted(gtB)
    hits = np.array([len(set(recB.get(u, [])) & set(gtB[u])) for u in usB], np.float64)
    den = np.array([min(len(gtB[u]), K) for u in usB], np.float64)
    tag = VERSION + ("" if args.params == "{}" else "_p")
    np.save(OUTPUT_DIR / f"gnoesj_hitsB_{tag}.npy", np.stack([usB, hits, den]))
    if args.compare and (OUTPUT_DIR / f"gnoesj_hitsB_{args.compare}.npy").exists():
        u0, h0, _ = np.load(OUTPUT_DIR / f"gnoesj_hitsB_{args.compare}.npy")
        assert np.array_equal(u0, usB)
        d = hits - h0
        idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
        boots = d[idx].sum(1) / den[idx].sum(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        log(f"[paired bootstrap] {tag} − {args.compare}: {d.sum() / den.sum():+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]  "
            f"P(차이≤0)={(boots <= 0).mean():.3f}")

    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    log("feature 중요도(gain, 상위 25):\n" + (imp / imp.sum()).head(25).round(4).to_string())
    (OUTPUT_DIR / "gnoesj_ranker_importance.csv").write_text((imp / imp.sum()).to_csv(), encoding="utf-8")

    if args.no_submit:
        return

    # ───────── 제출 단계 ─────────
    rounds, n_folds = int(best_it * 1.1), 1 + len(extra)
    full = pd.concat([with_pos(F)] + extra)
    del F, FB, trainA, validB, extra
    log(f"전체 fold·유저로 랭커 재학습: {len(full):,}행, {rounds} rounds, 시드 {args.n_models}개 평균")
    dfull = lgb.Dataset(full[feats], full["y"], free_raw_data=False)
    models = [lgb.train({**PARAMS, "seed": 42 + s}, dfull, num_boost_round=rounds) for s in range(args.n_models)]
    del full, dfull
    log("제출용 FeatureBuilder (전체 train)")
    test_users = load_test_users()
    cfg = VERSIONS[VERSION]
    fb = FeatureBuilder(train, M, extra=cfg["extra"])
    Ft = fb.build(test_users, n_cand=args.n_cand, cand_extra=cfg["cand_extra"])
    del fb
    Ft["pred"] = np.mean([m.predict(Ft[feats]) for m in models], axis=0)
    pd.to_pickle(Ft[["user_id", "item_id", "pred"]], OUTPUT_DIR / "gnoesj_test_pred.pkl")
    save_submission(top_k(Ft, "pred"), test_users, f"gnoesj_ranker_{VERSION}_f{n_folds}" + (f"_no-{'-'.join(args.drop)}" if args.drop else ""),
                    seen=user_item_sets(train))


if __name__ == "__main__":
    main()
