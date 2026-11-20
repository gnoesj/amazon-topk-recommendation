"""Interacted Ranker v3.

End-to-end competition pipeline:
  multi-source V8 candidates + FREEDOM + SimpleX candidates;
  positive/negative review semantics and Review-TFIDF;
  directional multi-window ordering-artifact features;
  XGBoost + MLP + DCN-V2 with one-pass blend-weight search;
  user-adaptive ranker blending and adaptive Q/P prediction blending.

All information comes from the files supplied by the competition.  The
ordering artifact is deliberately isolated and logged because it is permitted
for this competition but is not expected to generalise.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import zobbo0408_integrated_ranker_v2 as V2  # noqa: E402
from zobbo0408_v3_features import (  # noqa: E402
    OrderingPack, ReviewPreferencePack, SimpleXConfig,
    ensure_simplex, make_builder_class,
)
from zobbo0408_v3_models import (  # noqa: E402
    predict_catboost, predict_dcn, train_catboost, train_dcn,
)

FT, R, E15, NN, SL = V2.FT, V2.R, V2.E15, V2.NN, V2.SL
from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402

FOLDS = (42, *range(1, 16), *range(24, 40))
EVAL_FOLDS = V2.EVAL_FOLDS
DEFAULT_P_FOLDS = tuple(range(16, 24))
VAL_SEED = V2.VAL_SEED

CACHE = OUTPUT_DIR / "zobbo0408_interacted_ranker_v3"
SAMPLES = CACHE / "samples"
MODELS = CACHE / "models"
SIMPLEX = CACHE / "simplex"
PREDICTIONS = CACHE / "predictions"
REFERENCE = CACHE / "qmap_reference.pkl"
POLICY_PATH = CACHE / "blend_policy.json"
META_PATH = CACHE / "run_metadata.json"

EnhancedBuilder = make_builder_class(FT)


def log(message):
    print(message, flush=True)


def release():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def sample_path(fold, side):
    return SAMPLES / f"fold{fold}_{'AB'[side]}_sub.pkl"


def simplex_path(fold):
    return SIMPLEX / f"simplex_o{fold}.pt"


def prediction_path(kind, fold):
    return PREDICTIONS / f"{kind}_{fold}.pkl"


def reduced_paths(paths, side, keep, label):
    """Keep every positive and a deterministic fraction of negatives."""
    directory = SAMPLES / f"{label}{round(keep * 100)}"; directory.mkdir(parents=True, exist_ok=True)
    result = []
    for fold, source in zip(FOLDS, paths):
        target = directory / f"fold{fold}_{'AB'[side]}.pkl"; result.append(target)
        if target.exists(): continue
        frame = pd.read_pickle(source)
        rng = np.random.default_rng(zlib.crc32(str(target).encode()))
        mask = (frame.y.to_numpy() == 1) | (rng.random(len(frame)) < keep)
        pd.to_pickle(frame.loc[mask].reset_index(drop=True), target)
        del frame; release()
    return result


def setup(args):
    V2.assert_environment()
    for path in (CACHE, SAMPLES, MODELS, SIMPLEX, PREDICTIONS): path.mkdir(parents=True, exist_ok=True)
    E15.MDIR = MODELS
    E15.NEG_RATE = args.negative_rate
    R.KIND = "xgb"
    R.XGB_PARAMS["device"] = "cuda" if V2.gpu.cuda_ok() else "cpu"
    log("[policy] LightGCN=removed candidate_sources=V8+FREEDOM+SimpleX")
    log("[policy] review=semantic-positive/negative+Review-TFIDF ordering=directional-windows")


def simplex_config(args):
    return SimpleXConfig(
        dim=args.simplex_dim, max_history=args.simplex_history,
        negatives=args.simplex_negatives, epochs=args.simplex_epochs,
        seed=42,
    )


def simplex_bundle(fold, history, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return ensure_simplex(simplex_path(fold), history, simplex_config(args), device)


def build_context(history, metadata, freedom_state, sx_bundle, args):
    builder = EnhancedBuilder(history, metadata).configure_v3(freedom_state, sx_bundle)
    review = ReviewPreferencePack(history, metadata, args.review_features)
    ordering = OrderingPack(history)
    return builder, review, ordering


def sanitize(frame):
    numeric = frame.select_dtypes(include=[np.number]).columns
    for column in numeric:
        values = frame[column].to_numpy(copy=False)
        if np.issubdtype(values.dtype, np.floating):
            np.nan_to_num(values, copy=False, nan=0., posinf=0., neginf=0.)
    return frame


def build_base_frame(context, users, validation=None):
    builder, review, ordering = context
    frame = builder.build(users, batch=512)
    if validation is not None: frame = FT.label(frame, validation)
    frame = FT.add_rank_features(frame, R.RANKED)
    frame = ordering.add(frame)
    return sanitize(frame)


def finish_frame(context, frame):
    frame = context[1].add(frame)
    return sanitize(frame)


def build_frame(context, users, validation=None, unlabeled_only=False):
    frame = build_base_frame(context, users, validation)
    if unlabeled_only:
        frame = frame.loc[frame.y.to_numpy() == 0].reset_index(drop=True)
    frame = finish_frame(context, frame)
    log(f"[v3-frame] rows={len(frame):,} columns={frame.shape[1]}")
    return frame


def user_chunks(users, size):
    users = np.asarray(users, np.int32)
    for start in range(0, len(users), size):
        yield start // size, users[start:start + size]


def deterministic_sample(frame, name, rate):
    frame = R.with_pos(frame).reset_index(drop=True)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    keep = (frame.y.to_numpy() == 1) | (rng.random(len(frame)) < rate)
    return frame.loc[keep].reset_index(drop=True)


def prepare_samples(args):
    full = load_train(); users_a, users_b = V2.fixed_halves(); metadata = FT.load_M(); assets = V2.FreedomAssets()
    for fold in FOLDS:
        targets = [sample_path(fold, side) for side in (0, 1)]
        if all(path.exists() for path in targets) and (fold != 42 or REFERENCE.exists()):
            log(f"[prepare] fold={fold} cached"); continue
        started = time.time(); history, validation = split_per_user(full, seed=fold)
        freedom = V2.fold_embedding(fold, full, assets)
        sx = simplex_bundle(fold, history, args)
        context = build_context(history, metadata, freedom, sx, args)
        for side, users in enumerate((users_a, users_b)):
            target = targets[side]
            need_ref = fold == 42 and side == 1 and not REFERENCE.exists()
            if target.exists() and not need_ref: continue
            parts, references, before = [], [], 0
            chunk_count = int(np.ceil(len(users) / args.user_chunk))
            reference_n = int(np.ceil(1_500_000 / chunk_count)) if need_ref else 0
            for chunk_id, chunk_users in user_chunks(users, args.user_chunk):
                base = build_base_frame(context, chunk_users, validation)
                before += len(base)
                if need_ref:
                    reference = base.sample(min(reference_n, len(base)), random_state=chunk_id)
                    references.append(finish_frame(context, reference.reset_index(drop=True)))
                if not target.exists():
                    sampled = deterministic_sample(
                        base, f"{target.stem}_{chunk_id}", args.negative_rate
                    )
                    parts.append(finish_frame(context, sampled))
                del base; release()
                log(f"[prepare-chunk] fold={fold} side={'AB'[side]} chunk={chunk_id + 1}/{chunk_count}")
            if not target.exists():
                sampled = pd.concat(parts, ignore_index=True); pd.to_pickle(sampled, target)
                log(f"[prepare] fold={fold} side={'AB'[side]} rows={before:,}->{len(sampled):,} positives={int(sampled.y.sum()):,}")
                del sampled, parts
            if need_ref:
                reference = pd.concat(references, ignore_index=True)
                if len(reference) > 1_500_000:
                    reference = reference.sample(1_500_000, random_state=0).reset_index(drop=True)
                pd.to_pickle(reference, REFERENCE)
                log(f"[prepare] qmap-reference rows={len(reference):,}")
                del reference, references
            release()
        del context, sx, freedom, history, validation; release()
        log(f"[prepare] fold={fold} time={(time.time()-started)/60:.1f}m")
    assets.close()


def feature_list():
    frame = pd.read_pickle(sample_path(42, 0)).iloc[:5]
    features = R.feats_of(frame, "raw")
    v3_prefixes = (
        "s_freedom", "s_simplex", "r_freedom", "r_simplex",
        "z_freedom", "z_simplex", "pct_freedom", "pct_simplex",
        "src_freedom", "src_simplex", "rev_", "pref_", "item_verified",
        "item_helpful", "v3_", "ord_prev_", "ord_next_", "ord_repeat_",
        "ord_near_", "r_ord_prev_", "r_ord_next_",
    )
    cat_features = [column for column in features if not column.startswith(v3_prefixes)]
    log(f"[features] extended={len(features)} catboost_base={len(cat_features)}")
    return features, cat_features


def train_side(side, features, cat_features, args):
    users_a, users_b = V2.fixed_halves(); own, other = ((users_a, users_b) if side == 0 else (users_b, users_a))
    val_users = np.random.default_rng(VAL_SEED).choice(np.sort(own), len(own)//10, replace=False)
    paths = [sample_path(fold, side) for fold in FOLDS]
    suffix = "A" if side == 0 else "B"
    xgb_models = E15.train_xgb(f"v3_xgb_{suffix}", paths, features, val_users, other)
    cat_models = train_catboost(
        f"v3_cat_{suffix}", paths, cat_features, val_users, MODELS,
        seeds=tuple(args.cat_seeds), keep_negative=args.cat_negative_keep,
    )
    mlp_paths = reduced_paths(paths, side, args.mlp_negative_keep, "mlp")
    mlp_models = E15.train_mlp(f"v3_mlp_{suffix}", mlp_paths, features, val_users)
    dcn_models = train_dcn(
        f"v3_dcn_{suffix}", paths, features, val_users, MODELS,
        seeds=tuple(args.seeds), epochs=args.dcn_epochs,
    )
    return xgb_models, mlp_models, dcn_models, cat_models


def predict_components(frame, models, features, cat_features, negative_rate, cat_negative_keep, mlp_negative_keep):
    xgb_models, mlp_models, dcn_models, cat_models = models
    px = E15.calibrate(np.mean([R.predict(m, frame, features, trees) for m, trees in xgb_models], 0), negative_rate)
    prep, networks = mlp_models
    pm = E15.calibrate(
        NN.predict(networks, prep.transform(frame[features].to_numpy(np.float32))),
        negative_rate * mlp_negative_keep,
    )
    pdcn = E15.calibrate(predict_dcn(dcn_models, frame, features), negative_rate)
    pcat = E15.calibrate(
        predict_catboost(cat_models, frame, cat_features),
        negative_rate * cat_negative_keep,
    )
    return px.astype(np.float32), pm.astype(np.float32), pdcn.astype(np.float32), pcat.astype(np.float32)


def weight_grid(step, center=None, radius=None):
    units = int(round(1 / step))
    for x in range(units + 1):
        for m in range(units - x + 1):
            for d in range(units - x - m + 1):
                c = units - x - m - d
                weights = np.array([x, m, d, c], np.float32) / units
                if center is None or np.max(np.abs(weights - center)) <= radius + 1e-8:
                    yield weights


def user_weights(frame, base):
    """Transparent per-user gate; all adjustments are shrunk toward validated global weights."""
    u = frame.user_id.to_numpy(np.int32)
    hist = frame.v3_hist_len.to_numpy(np.float32)
    narrow = frame.v3_taste_narrow.to_numpy(np.float32)
    w = np.repeat(np.asarray(base, np.float32)[None, :], len(frame), axis=0)
    short, long = hist <= 10, hist >= 25
    w[short] += np.array([-0.05, 0.00, 0.10, -0.05], np.float32)
    w[long] += np.array([0.04, 0.02, -0.10, 0.04], np.float32)
    focused = narrow >= .60
    w[focused] += np.array([-0.03, 0.01, 0.05, -0.03], np.float32)
    w = np.maximum(w, .02); w /= w.sum(1, keepdims=True)
    return w


def blend(frame, components, base_weights, dynamic=True):
    matrix = np.stack(components, 1)
    if not dynamic: return (matrix @ np.asarray(base_weights, np.float32)).astype(np.float32)
    return np.sum(matrix * user_weights(frame, base_weights), 1).astype(np.float32)


def evaluate_score(frame, score, truth, users):
    hits = SL.hits(frame.user_id.to_numpy(), frame.item_id.to_numpy(), score, truth, users)
    den = np.array([min(len(truth.get(int(user), ())), K) for user in users], np.float64)
    return float(hits.sum() / max(den.sum(), 1)), hits, den


def local_search(models_a, features, cat_features, args):
    full = load_train(); _, users_b = V2.fixed_halves(); eval_users, _ = SL.split_b(users_b)
    metadata = FT.load_M(); assets = V2.FreedomAssets(); records = []
    for fold in EVAL_FOLDS:
        history, validation = split_per_user(full, seed=fold)
        freedom = V2.fold_embedding(fold, full, assets); sx = simplex_bundle(fold, history, args)
        context = build_context(history, metadata, freedom, sx, args)
        truth_all = gt_from_df(validation); truth = {int(u): truth_all.get(int(u), set()) for u in eval_users}
        compact_parts, component_parts = [], [[], [], [], []]
        chunk_count = int(np.ceil(len(eval_users) / args.user_chunk))
        for chunk_id, chunk_users in user_chunks(eval_users, args.user_chunk):
            frame = build_frame(context, chunk_users, validation)
            components = predict_components(
                frame, models_a, features, cat_features,
                args.negative_rate, args.cat_negative_keep, args.mlp_negative_keep,
            )
            compact_parts.append(frame[["user_id", "item_id", "v3_hist_len", "v3_taste_narrow"]].copy())
            for index, values in enumerate(components):
                component_parts[index].append(values)
            log(f"[local-chunk] fold={fold} chunk={chunk_id + 1}/{chunk_count} rows={len(frame):,}")
            del frame, components; release()
        compact = pd.concat(compact_parts, ignore_index=True)
        components = tuple(np.concatenate(parts) for parts in component_parts)
        records.append((compact, components, truth))
        del compact_parts, component_parts, context, sx, freedom, history, validation; release()

    best_score, best_weights = -1., None
    def search(grid, stage):
        nonlocal best_score, best_weights
        for weights in grid:
            hit_sum = den_sum = 0.
            for frame, components, truth in records:
                score = blend(frame, components, weights, dynamic=False)
                _, hits, den = evaluate_score(frame, score, truth, eval_users)
                hit_sum += hits.sum(); den_sum += den.sum()
            recall = float(hit_sum / den_sum)
            log(f"[blend-{stage}] xgb={weights[0]:.2f} mlp={weights[1]:.2f} dcn={weights[2]:.2f} cat={weights[3]:.2f} Recall@20={recall:.5f}")
            if recall > best_score: best_score, best_weights = recall, weights.copy()
    coarse = max(.10, args.blend_step * 2)
    search(weight_grid(coarse), "coarse")
    coarse_best = best_weights.copy()
    if args.blend_step < coarse:
        search(weight_grid(args.blend_step, coarse_best, coarse), "fine")

    dynamic_hits = dynamic_den = 0.
    for frame, components, truth in records:
        score = blend(frame, components, best_weights, dynamic=True)
        _, hits, den = evaluate_score(frame, score, truth, eval_users)
        dynamic_hits += hits.sum(); dynamic_den += den.sum()
    dynamic_score = float(dynamic_hits / dynamic_den)
    use_dynamic = dynamic_score > best_score
    policy = {
        "global_weights": best_weights.tolist(), "global_recall20": best_score,
        "dynamic_recall20": dynamic_score, "blend_step": args.blend_step,
        "use_dynamic": use_dynamic,
        "gate": {"short_max":10, "long_min":25, "narrow_min":.60, "shrink":"fixed transparent adjustments"},
    }
    POLICY_PATH.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    log(f"[best-global] Recall@20={best_score:.5f} weights={best_weights.tolist()}")
    log(f"[validation] Interacted-Ranker-v3 dynamic Recall@20={dynamic_score:.5f}")
    log(f"[blend-policy] selected={'dynamic' if use_dynamic else 'global'}")
    records.clear()
    assets.close(); release()
    return (dynamic_score if use_dynamic else best_score), policy


def load_policy():
    if POLICY_PATH.exists(): return json.loads(POLICY_PATH.read_text())
    policy = {"global_weights":[.35,.25,.20,.20], "dynamic_recall20":None, "use_dynamic":False}
    log("[blend-policy] local cache missing; using conservative four-ranker blend")
    return policy


def narrow(frame, score):
    return pd.DataFrame({"pred":score.astype(np.float32)}, index=R._key(frame))


def qmap_columns(features, reference):
    return [c for c in features if c in reference.columns and not c.startswith(("r_", "z_", "pct_"))]


def build_q(full, models_a, models_b, features, cat_features, policy, args, assets):
    path = prediction_path("Q", "test")
    if path.exists(): return pd.read_pickle(path)
    reference = pd.read_pickle(REFERENCE); metadata = FT.load_M()
    freedom = V2.full_embedding(full, assets); sx = simplex_bundle("test", full, args)
    context = build_context(full, metadata, freedom, sx, args)
    parts=[]
    for side, users in enumerate(V2.fixed_halves()):
        chunk_count = int(np.ceil(len(users) / args.user_chunk))
        for chunk_id, chunk_users in user_chunks(users, args.user_chunk):
            frame = build_frame(context, chunk_users)
            R.qmap(frame, reference, qmap_columns(features, reference))
            ca = predict_components(frame, models_a, features, cat_features, args.negative_rate, args.cat_negative_keep, args.mlp_negative_keep)
            cb = predict_components(frame, models_b, features, cat_features, args.negative_rate, args.cat_negative_keep, args.mlp_negative_keep)
            components = tuple((a+b)*.5 for a,b in zip(ca,cb))
            parts.append(narrow(frame, blend(frame, components, policy["global_weights"], policy.get("use_dynamic", False))))
            log(f"[Q-chunk] side={'AB'[side]} chunk={chunk_id + 1}/{chunk_count} rows={len(frame):,}")
            del frame, ca, cb, components; release()
    result=pd.concat(parts); pd.to_pickle(result,path)
    del context, sx, freedom, reference; release(); return result


def build_p_fold(fold, full, models_a, models_b, features, cat_features, policy, args, metadata, assets):
    path=prediction_path("P",fold)
    if path.exists(): return pd.read_pickle(path)
    history, validation=split_per_user(full,seed=fold)
    freedom=V2.fold_embedding(fold,full,assets); sx=simplex_bundle(fold,history,args)
    context=build_context(history,metadata,freedom,sx,args); parts=[]
    for side, users in enumerate(V2.fixed_halves()):
        models=models_b if side==0 else models_a
        chunk_count = int(np.ceil(len(users) / args.user_chunk))
        for chunk_id, chunk_users in user_chunks(users, args.user_chunk):
            frame=build_frame(context,chunk_users,validation,unlabeled_only=True)
            components=predict_components(frame,models,features,cat_features,args.negative_rate,args.cat_negative_keep,args.mlp_negative_keep)
            parts.append(narrow(frame,blend(frame,components,policy["global_weights"],policy.get("use_dynamic",False))))
            log(f"[P-chunk] fold={fold} side={'AB'[side]} chunk={chunk_id + 1}/{chunk_count} rows={len(frame):,}")
            del frame,components; release()
    result=pd.concat(parts); pd.to_pickle(result,path)
    del context,sx,freedom,history,validation; release(); return result


def average_p(paths):
    frames=[]
    for j,path in enumerate(paths,1):
        f=pd.read_pickle(path).rename(columns={"pred":f"p{j}"}); frames.append(f)
    joined=pd.concat(frames,axis=1)
    result=pd.DataFrame(index=joined.index)
    result["pred"]=joined.mean(1).astype(np.float32)
    result["std"]=joined.std(1).fillna(0).astype(np.float32)
    return result


def final_submission(models_a,models_b,features,cat_features,policy,args):
    full=load_train(); metadata=FT.load_M(); assets=V2.FreedomAssets()
    q=build_q(full,models_a,models_b,features,cat_features,policy,args,assets); paths=[]
    for fold in args.p_folds:
        build_p_fold(fold,full,models_a,models_b,features,cat_features,policy,args,metadata,assets)
        paths.append(prediction_path("P",fold))
    assets.close(); p=average_p(paths)
    merged=q.join(p,how="outer",lsuffix="_q",rsuffix="_p")
    keys=merged.index.to_numpy(np.int64); users=(keys//100000).astype(np.int32); items=(keys%100000).astype(np.int32)
    counts=np.bincount(full.user_id,minlength=36043).astype(np.float32)
    instability=pd.Series(merged["std"].fillna(0).to_numpy()).groupby(users).mean()
    unstable=instability.reindex(users,fill_value=0).to_numpy(np.float32)
    if unstable.max()>0: unstable/=unstable.max()
    p_weight=np.clip(args.p_weight + .15*unstable + .08*(counts[users]>=25) - .08*(counts[users]<=10),.25,.80)
    qv=merged.pred_q.fillna(0).to_numpy(np.float32); pv=merged.pred_p.fillna(0).to_numpy(np.float32)
    score=((1-p_weight)*qv+p_weight*pv).astype(np.float32)
    recommendations=R.top_k(users,items,score)
    path=save_submission(recommendations,load_test_users(),args.submission_name,seen=user_item_sets(full))
    log(f"[submission] ready={path}"); return path


def parse_args():
    p=argparse.ArgumentParser(description="Interacted Ranker v3")
    p.add_argument("--mode",choices=("prepare","local","final","all"),default="all")
    p.add_argument("--p-folds",type=int,nargs="+",default=list(DEFAULT_P_FOLDS))
    p.add_argument("--negative-rate",type=float,default=.20)
    p.add_argument("--p-weight",type=float,default=.50)
    p.add_argument("--blend-step",type=float,default=.05)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--cat-seeds",type=int,nargs="+",default=[42,43])
    p.add_argument("--cat-negative-keep",type=float,default=.50)
    p.add_argument("--mlp-negative-keep",type=float,default=.50)
    p.add_argument("--dcn-epochs",type=int,default=6)
    p.add_argument("--simplex-dim",type=int,default=64)
    p.add_argument("--simplex-history",type=int,default=100)
    p.add_argument("--simplex-negatives",type=int,default=100)
    p.add_argument("--simplex-epochs",type=int,default=40)
    p.add_argument("--review-features",type=int,default=30000)
    p.add_argument("--user-chunk",type=int,default=1000,
                   help="후보/특징/예측을 한 번에 처리할 사용자 수 (메모리 절약)")
    p.add_argument("--submission-name",default="zobbo0408_interacted_ranker_v3")
    return p.parse_args()


def main():
    args=parse_args(); setup(args); validation=None; submission=None
    prepare_samples(args)
    if args.mode=="prepare": return
    features,cat_features=feature_list(); models_a=train_side(0,features,cat_features,args)
    if args.mode in ("local","all"): validation,policy=local_search(models_a,features,cat_features,args)
    else: policy=load_policy()
    if args.mode=="local": return
    models_b=train_side(1,features,cat_features,args)
    submission=final_submission(models_a,models_b,features,cat_features,policy,args)
    META_PATH.write_text(json.dumps({
        "pipeline":"Interacted Ranker v3", "features":len(features),
        "validation_recall20":validation, "submission":str(submission),
        "arguments":vars(args), "blend_policy":policy,
        "components":["V8 multi-source","FREEDOM","SimpleX","Review-TFIDF","positive/negative semantic reviews","directional ordering","XGBoost","MLP","DCN-V2","CatBoost-base"],
    },indent=2),encoding="utf-8")


if __name__=="__main__": main()

