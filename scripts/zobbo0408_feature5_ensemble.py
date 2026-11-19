"""Rerank candidates from the four new information models with the fifth model.

Components: SASRec, Review-TFIDF, Image-SimCLR, Metadata Two-Tower.
Interaction model: the learned nonlinear score reranker.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_reviews, load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from zobbo0408_ensemble import minmax_rows  # noqa: E402
from zobbo0408_image_simclr import build_score as build_image_score  # noqa: E402
from zobbo0408_lightgcn import choose_device, seed_everything  # noqa: E402
from zobbo0408_metadata_tower import (  # noqa: E402
    Config as MetadataConfig,
    MetadataTower,
    build_metadata,
    make_score as metadata_score,
)
from zobbo0408_review_tfidf import build_model as build_review_model  # noqa: E402
from zobbo0408_sasrec import (  # noqa: E402
    Config as SASConfig,
    SASRec,
    build_sequences,
    score_fn as sasrec_score,
)
from zobbo0408_score_reranker import (  # noqa: E402
    Reranker,
    fit_reranker,
    recommend,
    user_context,
)


def best_checkpoint(pattern, predicate=None):
    candidates=[]
    for path in OUTPUT_DIR.glob(pattern):
        checkpoint=torch.load(path,map_location="cpu",weights_only=False)
        if predicate is None or predicate(checkpoint):
            candidates.append((float(checkpoint.get("validation",-1)),path,checkpoint))
    if not candidates: raise FileNotFoundError(f"No checkpoint: {pattern}")
    score,path,checkpoint=max(candidates,key=lambda x:x[0])
    print(f"[checkpoint] {path} validation={score:.5f}")
    return checkpoint


def build_new_components(train_part,args,device):
    sas_ckpt=best_checkpoint(
        "*_zobbo0408_sasrec_validation.pt",
        lambda x: x.get("config",{}).get("split")=="random"
        and x.get("config",{}).get("padding_fix",False),
    )
    sas_config=SASConfig(**{k:v for k,v in sas_ckpt["config"].items() if k in SASConfig.__dataclass_fields__})
    sas_model=SASRec(sas_config).to(device); sas_model.load_state_dict(sas_ckpt["state_dict"]); sas_model.eval()
    sequences=build_sequences(train_part); raw_sas=sasrec_score(sas_model,sequences,device,sas_config.max_len)

    reviews=load_reviews(["title","text","helpful_vote","verified_purchase"])
    _,raw_review=build_review_model(train_part,reviews,args.review_features,"word",2)

    image_path=OUTPUT_DIR/"zobbo0408_image_embeddings.npy"
    image_embeddings=np.load(image_path); _,raw_image=build_image_score(train_part,image_embeddings)
    print(f"[image] {image_path} shape={image_embeddings.shape}")

    meta_ckpt=best_checkpoint("*_zobbo0408_metadata_tower_validation.pt")
    meta_config=MetadataConfig(**{k:v for k,v in meta_ckpt["config"].items() if k in MetadataConfig.__dataclass_fields__})
    categorical,numeric,sizes=build_metadata()
    meta_model=MetadataTower(meta_config,sizes,categorical,numeric).to(device)
    meta_model.load_state_dict(meta_ckpt["state_dict"]); meta_model.eval(); raw_meta=metadata_score(meta_model,device)

    def components(users):
        return [
            minmax_rows(raw_sas(users).astype(np.float32)),
            minmax_rows(raw_review(users).astype(np.float32)),
            minmax_rows(raw_image(users).astype(np.float32)),
            minmax_rows(raw_meta(users).astype(np.float32)),
        ]
    return to_csr(train_part),components


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate-k",type=int,default=200)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--negatives",type=int,default=20)
    p.add_argument("--batch-users",type=int,default=32)
    p.add_argument("--train-batch",type=int,default=4096)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--review-features",type=int,default=30000)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--device",default="auto")
    p.add_argument("--no-submit",action="store_true")
    return p.parse_args()


def main():
    args=parse_args(); seed_everything(args.seed); device=choose_device(args.device)
    train=load_train(); train_part,validation=split_per_user(train,mode="random"); gt=gt_from_df(validation)
    profile,components=build_new_components(train_part,args,device); contexts=user_context(train_part)
    users=np.array(sorted(gt),dtype=np.int32); rng=np.random.default_rng(args.seed); rng.shuffle(users)
    cut=len(users)//2; gate_users,eval_users=users[:cut],users[cut:]
    model=Reranker().to(device)
    fit_reranker(model,gate_users,gt,profile,components,contexts,args,device)
    recs,review_only=recommend(model,eval_users,profile,components,contexts,args,device,gt,
                               baseline_weights=np.array([0.,1.,0.,0.],dtype=np.float32))
    eval_gt={int(u):gt[int(u)] for u in eval_users}
    print(f"[review-only-same-users] Recall@20={recall_at_k(review_only,eval_gt):.5f}")
    result=recall_at_k(recs,eval_gt)
    print(f"[validation] Feature5-Ensemble Recall@20={result:.5f} users={len(eval_users):,}")
    torch.save({"state_dict":model.state_dict(),"candidate_k":args.candidate_k,"validation":result},
               OUTPUT_DIR/f"zobbo0408_feature5_ensemble_k{args.candidate_k}.pt")


if __name__=="__main__": main()
