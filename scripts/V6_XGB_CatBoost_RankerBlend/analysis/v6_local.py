"""V6 설계 근거 — 종류가 다른 랭커를 같은 로컬 검증에서 비교하고, 섞었을 때의 효과를 잰다.

로컬 검증은 V3와 같은 방식입니다 (analysis/v3_check.py):
  학습 = fold 42·1·2의 A 유저 중 정답이 후보에 있는 유저, 평가 = fold 42의 B 유저, 조기 종료도 fold 42 B 유저.
모델 종류
  xgb  지금 쓰는 XGBoost (GPU, 잎 31개 lossguide)                        ← V3~V5 랭커
  cat  CatBoost (GPU, 깊이 8 대칭 트리)                                    ← 트리 모양·분할 방식이 다름
  lgb  LightGBM (CPU, 잎 31개)                                            ← xgb와 거의 같은 설정 (대조군)
모두 같은 98개 feature, 같은 목적(정답 여부 이진 분류)이라 출력이 확률로 같은 척도입니다.
그래서 V3~V5 제출 단계(분위 매핑 Q + 서브샘플 평균 P, 후보가 아니면 0점)에 그대로 섞을 수 있습니다.

모델과 B 유저 예측은 outputs/V6_local/에 저장하고, 다시 실행하면 재사용합니다.

    python scripts/V6_XGB_CatBoost_RankerBlend/analysis/v6_local.py --kinds xgb cat
    python scripts/V6_XGB_CatBoost_RankerBlend/analysis/v6_local.py --kinds xgb cat lgb      # lgb는 CPU라 오래 걸림
"""
import argparse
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

from src.config import K, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

D = OUTPUT_DIR / "V6_local"
SEEDS = (42, 43)
CAT_PARAMS = dict(loss_function="Logloss", eval_metric="Logloss", learning_rate=0.06, depth=8, l2_leaf_reg=10,
                  border_count=254, iterations=6000, od_type="Iter", od_wait=150, use_best_model=True,
                  task_type="GPU", devices="0", thread_count=12, verbose=500,
                  train_dir=str(OUTPUT_DIR / "catboost_info"))  # 학습 로그 위치 (결과에는 영향 없음)
EXT = {"xgb": "json", "cat": "cbm", "lgb": "txt"}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}")


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def model_path(kind, seed):
    return D / f"{kind}_s{seed}.{EXT[kind]}"


def train_kind(kind, train_paths, dva_path, feats):
    """kind의 시드별 모델을 학습해 저장 (이미 있으면 건너뜀). 학습 행렬을 만들고 원본 표는 바로 지워 메모리를 아낀다."""
    todo = [s for s in SEEDS if not model_path(kind, s).exists()]
    if not todo:
        return
    t = time.time()
    F = pd.concat([pd.read_pickle(q) for q in train_paths], ignore_index=True)
    n = len(F)
    if kind == "xgb":
        R.KIND = "xgb"
        dtr = R.dmat(F, feats)
        del F
        V = pd.read_pickle(dva_path)
        dva = R.dmat(V, feats, ref=dtr)
        del V
    elif kind == "cat":
        from catboost import Pool

        X, y = F[feats].to_numpy(np.float32), F["y"].to_numpy()
        del F
        dtr = Pool(X, y)
        del X
        V = pd.read_pickle(dva_path)
        X, y = V[feats].to_numpy(np.float32), V["y"].to_numpy()
        del V
        dva = Pool(X, y)
        del X
    else:
        import lightgbm as lgb

        dtr = lgb.Dataset(F[feats], F["y"], free_raw_data=True).construct()
        del F
        V = pd.read_pickle(dva_path)
        dva = lgb.Dataset(V[feats], V["y"], reference=dtr, free_raw_data=True).construct()
        del V
    log(f"[{kind}] 학습 행렬 준비 {n:,}행 x {len(feats)}열 ({time.time() - t:.0f}s)")
    for s in todo:
        t = time.time()
        if kind == "xgb":
            m, nt = R.fit(dtr, s, dva)
            m.save_model(model_path(kind, s))
        elif kind == "cat":
            from catboost import CatBoostClassifier

            m = CatBoostClassifier(**CAT_PARAMS, random_seed=s)
            m.fit(dtr, eval_set=dva)
            nt = m.tree_count_
            m.save_model(str(model_path(kind, s)))
        else:
            import lightgbm as lgb

            p = {**R.LGB_PARAMS, "seed": s, "learning_rate": 0.03}
            m = lgb.train(p, dtr, num_boost_round=6000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
            nt = m.best_iteration
            m.save_model(str(model_path(kind, s)), num_iteration=nt)
        (D / f"{kind}_s{s}.trees").write_text(str(int(nt)))  # 모델별 파일 (여러 프로세스가 동시에 써도 안전)
        log(f"[{kind}] seed {s}: 트리 {nt}개 ({time.time() - t:.0f}s)")
    del dtr, dva


def predict_kind(kind, s, OB, feats, chunk=2_000_000):
    out = np.empty(len(OB), np.float32)
    nt = int((D / f"{kind}_s{s}.trees").read_text())
    if kind == "xgb":
        import xgboost as xgb

        m = xgb.Booster()
        m.load_model(model_path(kind, s))
        return R.predict(m, OB, feats, nt)
    if kind == "cat":
        from catboost import CatBoostClassifier

        m = CatBoostClassifier()
        m.load_model(str(model_path(kind, s)))
        for a in range(0, len(OB), chunk):
            out[a:a + chunk] = m.predict(OB.iloc[a:a + chunk][feats].to_numpy(np.float32), prediction_type="Probability",
                                         thread_count=12)[:, 1]
        return out
    import lightgbm as lgb

    m = lgb.Booster(model_file=str(model_path(kind, s)))
    for a in range(0, len(OB), chunk):
        out[a:a + chunk] = m.predict(OB.iloc[a:a + chunk][feats], num_iteration=nt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["xgb", "cat"], choices=list(EXT))
    args = ap.parse_args()
    D.mkdir(exist_ok=True)
    R.XGB_PARAMS["eta"] = 0.03
    _, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
    usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    den = np.array([min(len(gt[u]), K) for u in usB], np.float64)

    # 1) 학습 (모델 종류별로 하나씩: 메모리에 학습 행렬 하나만)
    train_paths = []
    for o in (42, 1, 2):
        R.load_train_part(R.halves(o, None, A)[0])
        train_paths.append(R.halves(o, None, A)[0].with_name(R.halves(o, None, A)[0].stem + "pos.pkl"))
    hb = R.halves(SEED, None, A)[1]
    R.load_train_part(hb)
    dva_path = hb.with_name(hb.stem + "pos.pkl")
    feats = R.feats_of(pd.read_pickle(train_paths[0]).iloc[:5], "raw")
    for kind in args.kinds:
        train_kind(kind, train_paths, dva_path, feats)

    # 2) B 유저 예측 (fold 42 B 유저 전체 후보). 예측은 파일로 저장
    ui_path = D / "ob_ui.npy"
    need = [(k, s) for k in args.kinds for s in SEEDS if not (D / f"pred_{k}_s{s}.npy").exists()]
    if need or not ui_path.exists():
        t = time.time()
        OB = R.load(hb)
        np.save(ui_path, np.stack([OB["user_id"].to_numpy(), OB["item_id"].to_numpy()]))
        log(f"B 유저 후보 {len(OB):,}행 불러옴 ({time.time() - t:.0f}s)")
        for k, s in need:
            t = time.time()
            np.save(D / f"pred_{k}_s{s}.npy", predict_kind(k, s, OB, feats))
            log(f"[{k}] seed {s} 예측 ({time.time() - t:.0f}s)")
        del OB
    u, i = np.load(ui_path)
    P = {f"{k}_s{s}": np.load(D / f"pred_{k}_s{s}.npy") for k in args.kinds for s in SEEDS}

    def hits(pred):
        rec = R.top_k(u, i, pred)
        return np.array([len(set(rec.get(int(x), [])) & gt[x]) for x in usB], np.float64)

    def rc(h):
        return h.sum() / den.sum()

    # 3) 단독 점수: 시드별(V3 방식, 시드 평균한 적중 수) + 시드 예측 평균
    log("== 단독 (fold 42 B 유저)")
    H = {}
    for k in args.kinds:
        hs = [hits(P[f"{k}_s{s}"]) for s in SEEDS]
        H[k] = hits(np.mean([P[f"{k}_s{s}"] for s in SEEDS], axis=0))
        log(f"  {k}: 시드별 {' / '.join(f'{rc(h):.5f}' for h in hs)} (평균 {rc(np.mean(hs, 0)):.5f}) | "
            f"시드 {len(SEEDS)}개 예측 평균 {rc(H[k]):.5f}")
    ref = OUTPUT_DIR / "kwonyeonghun_hitsB_V3_raw.npy"
    if "xgb" in args.kinds and ref.exists():
        u0, h0, _ = np.load(ref)
        if np.array_equal(u0, usB):
            log(f"  (재현 확인) V3 기록 {rc(h0):.5f} vs 이번 xgb 시드별 평균 {rc(np.mean([hits(P[f'xgb_s{s}']) for s in SEEDS], 0)):.5f}")

    # 4) 다양성: 모델 종류 사이의 상관(로짓)과 top-20 겹침
    log("== 다양성 (시드 평균 예측끼리)")
    avg = {k: np.mean([P[f"{k}_s{s}"] for s in SEEDS], axis=0) for k in args.kinds}
    lg = {k: logit(v) for k, v in avg.items()}
    tops = {k: R.top_k(u, i, v) for k, v in avg.items()}
    pairs = [(a, b) for n, a in enumerate(args.kinds) for b in args.kinds[n + 1:]]
    for a, b in pairs:
        ov = np.mean([len(set(tops[a].get(int(x), [])) & set(tops[b].get(int(x), []))) for x in usB])
        log(f"  {a} vs {b}: 로짓 상관 {np.corrcoef(lg[a], lg[b])[0, 1]:.4f}, top-20 겹침 {ov:.2f}/20")
    sa = R.top_k(u, i, P["xgb_s42"]) if "xgb" in args.kinds else None
    if sa is not None:
        sb = R.top_k(u, i, P["xgb_s43"])
        log(f"  (참고) xgb 시드 42 vs 43: 로짓 상관 "
            f"{np.corrcoef(logit(P['xgb_s42']), logit(P['xgb_s43']))[0, 1]:.4f}, "
            f"top-20 겹침 {np.mean([len(set(sa.get(int(x), [])) & set(sb.get(int(x), []))) for x in usB]):.2f}/20")

    # 5) 혼합 (확률 평균). 기준 = xgb 시드 2개 예측 평균
    if "xgb" not in args.kinds:
        return
    log("== 혼합 (같은 비중 확률 평균). 기준 = xgb 시드 2개 예측 평균")
    base = H["xgb"]
    others = [k for k in args.kinds if k != "xgb"]
    combos = [("xgb", k) for k in others] + ([tuple(args.kinds)] if len(args.kinds) > 2 else [])
    for c in combos:
        h = hits(np.mean([avg[k] for k in c], axis=0))
        log(f"  {' + '.join(c)}: {rc(h):.5f}")
        R.paired(f"{' + '.join(c)} − xgb", h, base, den)
    # 모델 수를 맞춘 비교: xgb 1개 + 다른 종류 1개 vs xgb 2개 (같은 시드 수)
    for k in others:
        h = np.mean([hits((P[f"xgb_s{s}"] + P[f"{k}_s{s}"]) / 2) for s in SEEDS], axis=0)
        log(f"  [모델 2개끼리] xgb 1 + {k} 1 (시드별 평균): {rc(h):.5f}  vs  xgb 2개: {rc(base):.5f}")
        R.paired(f"xgb1+{k}1 − xgb2", h, base, den)
    # 비중 w를 B 유저 절반에서 고르고 나머지 절반에서 평가 (교차)
    for k in others:
        half = np.random.default_rng(7).random(len(usB)) < 0.5
        grid = np.round(np.arange(0, 1.01, 0.1), 2)
        hw = {w: hits((1 - w) * avg["xgb"] + w * avg[k]) for w in grid}
        pick = {}
        for name, m in (("앞", half), ("뒤", ~half)):
            pick[name] = max(grid, key=lambda w: hw[w][m].sum() / den[m].sum())
        h_cv = np.where(half, hw[pick["뒤"]], hw[pick["앞"]])  # 각 절반은 다른 절반에서 고른 w로 평가
        log(f"  [{k} 비중] " + " ".join(f"{w:g}:{rc(hw[w]):.5f}" for w in grid))
        log(f"  [{k} 비중, 교차 선택] 앞 절반이 고른 w={pick['앞']:g}, 뒤 절반이 고른 w={pick['뒤']:g} → {rc(h_cv):.5f}")
        R.paired(f"교차 선택 비중 xgb+{k} − xgb", h_cv, base, den)


if __name__ == "__main__":
    main()
