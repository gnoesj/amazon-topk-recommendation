"""Learned candidate reranker over the current four-model ensemble.

Inputs: Ordering Hybrid, LightGCN, metadata TF-IDF, and ALS scores.  A small
MLP learns nonlinear score interactions conditioned on each user's history.
Validation users are split into gate-train and gate-test groups to avoid
evaluating the reranker on the same users used to fit it.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import K, N_ITEMS, SEED  # noqa: E402
from src.data import load_test_users, load_train, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from zobbo0408_als import train_model  # noqa: E402
from zobbo0408_content_tfidf import build_content_model, build_item_features  # noqa: E402
from zobbo0408_ensemble import build_components, lightgcn_scores, load_lightgcn, minmax_rows  # noqa: E402
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402
from zobbo0408_ordering_hybrid import load_user_order  # noqa: E402
from zobbo0408_triple_ensemble import find_v1_checkpoint  # noqa: E402


BASE_WEIGHTS = np.array([1.0, .35, .60, .15], dtype=np.float32)


class Reranker(nn.Module):
    def __init__(self, input_dim=15):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.15),
                                     nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
    def forward(self, x): return self.network(x).squeeze(-1)


def user_context(train_df):
    grouped = train_df.groupby("user_id")
    count = grouped.size().reindex(range(36_043), fill_value=0).to_numpy(np.float32)
    mean = grouped["rating"].mean().reindex(range(36_043), fill_value=0).to_numpy(np.float32) / 5
    std = grouped["rating"].std().reindex(range(36_043), fill_value=0).fillna(0).to_numpy(np.float32) / 2
    first = grouped["timestamp"].min().reindex(range(36_043), fill_value=0).to_numpy(np.float64)
    last = grouped["timestamp"].max().reindex(range(36_043), fill_value=0).to_numpy(np.float64)
    scale = max(float(train_df["timestamp"].max() - train_df["timestamp"].min()), 1.)
    span = ((last-first)/scale).astype(np.float32)
    recency = ((last-train_df["timestamp"].min())/scale).astype(np.float32)
    return np.stack((np.log1p(count)/np.log(100), mean, std, span, recency), axis=1)


def build_base_models(train_df, order, checkpoint, item_features, args, device):
    profile, ordering = build_components(train_df, order, .65, .4, 100, .5, .4, .5)
    user_vectors, item_vectors, _ = load_lightgcn(checkpoint, train_df, device)
    _, content = build_content_model(train_df, item_features)
    als, _ = train_model(train_df, args.als_factors, .01, 30, 20., args.seed)
    def components(users):
        return [
            minmax_rows(ordering(users).astype(np.float32)),
            lightgcn_scores(users, user_vectors, item_vectors),
            minmax_rows(content(users).astype(np.float32)),
            minmax_rows((als.user_factors[users] @ als.item_factors.T).astype(np.float32)),
        ]
    return profile, components


def mask_seen(scores, rows):
    row_index = np.repeat(np.arange(scores.shape[0]), np.diff(rows.indptr))
    scores[row_index, rows.indices] = -np.inf


def candidate_batch(users, profile, component_fn, candidate_k):
    components = component_fn(users)
    rows = profile[users]
    candidate_sets = [set() for _ in users]
    for score in components:
        masked = score.copy(); mask_seen(masked, rows)
        top = np.argpartition(-masked, min(candidate_k, N_ITEMS-1), axis=1)[:, :candidate_k]
        for row in range(len(users)): candidate_sets[row].update(top[row].tolist())
    return components, candidate_sets


def interaction_features(base, context):
    pairs = [base[:, i]*base[:, j] for i in range(4) for j in range(i+1, 4)]
    return np.column_stack([base] + pairs + [np.repeat(context[None, :], len(base), axis=0)]).astype(np.float32)


def fit_reranker(model, train_users, gt, profile, component_fn, contexts, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    users = np.array(train_users, dtype=np.int32)
    # Base scores never change. Cache pairwise examples once instead of
    # recomputing four full score matrices on every MLP epoch.
    positive_parts=[]; negative_parts=[]; coverage_hit=coverage_total=0
    for start in range(0, len(users), args.batch_users):
        batch_users=users[start:start+args.batch_users]
        components,candidates=candidate_batch(batch_users,profile,component_fn,args.candidate_k)
        for row,user in enumerate(batch_users):
            cand=np.fromiter(candidates[row],dtype=np.int32); truth=set(gt[int(user)])
            pos=np.array([x for x in cand if int(x) in truth],dtype=np.int32)
            neg=np.array([x for x in cand if int(x) not in truth],dtype=np.int32)
            coverage_hit+=len(pos); coverage_total+=min(len(truth),K)
            if not len(pos) or not len(neg): continue
            take=min(len(neg),args.negatives*len(pos)); chosen=rng.choice(neg,take,replace=False)
            pos=np.repeat(pos, int(np.ceil(take/len(pos))))[:take]
            base_pos=np.column_stack([x[row,pos] for x in components]); base_neg=np.column_stack([x[row,chosen] for x in components])
            positive_parts.append(interaction_features(base_pos,contexts[int(user)]))
            negative_parts.append(interaction_features(base_neg,contexts[int(user)]))
        if (start // args.batch_users + 1) % 50 == 0:
            print(f"[cache] users={min(start+args.batch_users,len(users)):,}/{len(users):,}")
    positive=np.concatenate(positive_parts); negative=np.concatenate(negative_parts)
    print(f"[cache] pairs={len(positive):,} candidate_recall={coverage_hit/max(coverage_total,1):.5f}")
    for epoch in range(1, args.epochs+1):
        order=rng.permutation(len(positive)); model.train(); losses=[]
        for start in range(0,len(order),args.train_batch):
            idx=order[start:start+args.train_batch]
            pos=torch.from_numpy(positive[idx]).to(device); neg=torch.from_numpy(negative[idx]).to(device)
            optimizer.zero_grad(set_to_none=True); loss=F.softplus(model(neg)-model(pos)).mean(); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        print(f"[reranker] epoch={epoch} loss={np.mean(losses):.5f}")
    return model


def recommend(model, users, profile, component_fn, contexts, args, device, gt=None,
              baseline_weights=BASE_WEIGHTS):
    result={}; baseline={}; coverage_hit=coverage_total=0; model.eval()
    for start in range(0,len(users),args.batch_users):
        batch_users=users[start:start+args.batch_users]
        components,candidates=candidate_batch(batch_users,profile,component_fn,args.candidate_k)
        for row,user in enumerate(batch_users):
            cand=np.fromiter(candidates[row],dtype=np.int32)
            base=np.column_stack([x[row,cand] for x in components]); features=interaction_features(base,contexts[int(user)])
            with torch.no_grad(): values=model(torch.from_numpy(features).to(device)).cpu().numpy()
            top=cand[np.argsort(-values)[:K]].tolist(); result[int(user)]=top
            baseline_values=base @ baseline_weights
            baseline[int(user)]=cand[np.argsort(-baseline_values)[:K]].tolist()
            if gt is not None:
                truth=set(gt[int(user)]); coverage_hit+=len(set(cand.tolist())&truth); coverage_total+=min(len(truth),K)
    if gt is not None: print(f"[candidate] Recall@{args.candidate_k}={coverage_hit/max(coverage_total,1):.5f}")
    return (result, baseline) if gt is not None else result


def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",type=Path)
    p.add_argument("--candidate-k",type=int,default=200); p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--negatives",type=int,default=20); p.add_argument("--batch-users",type=int,default=64)
    p.add_argument("--train-batch",type=int,default=4096)
    p.add_argument("--lr",type=float,default=1e-3); p.add_argument("--als-factors",type=int,default=32)
    p.add_argument("--seed",type=int,default=SEED); p.add_argument("--split",choices=MODES,default="random")
    p.add_argument("--device",default="auto"); p.add_argument("--submit",action="store_true")
    p.add_argument("--no-submit",action="store_true"); return p.parse_args()


def main():
    args=parse_args(); seed_everything(args.seed); device=choose_device(args.device)
    train=load_train(); train_part,validation=split_per_user(train,mode=args.split); gt=gt_from_df(validation)
    order=load_user_order(); item_features=build_item_features(60_000,2)
    checkpoint=args.checkpoint or find_v1_checkpoint(submit=False)
    profile,components=build_base_models(train_part,order,checkpoint,item_features,args,device); contexts=user_context(train_part)
    all_users=np.array(sorted(gt),dtype=np.int32); rng=np.random.default_rng(args.seed); rng.shuffle(all_users)
    cut=len(all_users)//2; gate_users,eval_users=all_users[:cut],all_users[cut:]
    model=Reranker().to(device); fit_reranker(model,gate_users,gt,profile,components,contexts,args,device)
    recs,base_recs=recommend(model,eval_users,profile,components,contexts,args,device,gt)
    eval_gt={int(u):gt[int(u)] for u in eval_users}
    base_result=recall_at_k(base_recs,eval_gt); print(f"[baseline-same-users] Recall@20={base_result:.5f}")
    result=recall_at_k(recs,eval_gt); print(f"[validation] Score-Reranker Recall@20={result:.5f} users={len(eval_users):,}")
    from src.config import OUTPUT_DIR
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"candidate_k":args.candidate_k,"validation":result,
                "baseline_same_users":base_result},OUTPUT_DIR/f"zobbo0408_score_reranker_k{args.candidate_k}.pt")
    if args.submit:
        # Refit the gate with all validation users, then apply it to full-data base models.
        model=Reranker().to(device); fit_reranker(model,all_users,gt,profile,components,contexts,args,device)
        full_checkpoint=find_v1_checkpoint(submit=True); full_profile,full_components=build_base_models(train,order,full_checkpoint,item_features,args,device)
        test_users=load_test_users(); recs=recommend(model,test_users,full_profile,full_components,user_context(train),args,device)
        path=save_submission(recs,test_users,"zobbo0408_score_reranker",seen=user_item_sets(train)); print(f"[submission] {path}")


if __name__=="__main__": main()
