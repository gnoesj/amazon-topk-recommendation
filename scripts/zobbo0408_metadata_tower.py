"""GPU two-tower recommender using detailed competition item metadata."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_item_meta, load_test_users, load_train, to_csr, user_item_sets  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import MODES, split_per_user  # noqa: E402
from src.submission import save_submission  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from zobbo0408_lightgcn import choose_device, sample_unseen_items, seed_everything  # noqa: E402


@dataclass
class Config:
    dim: int = 64
    epochs: int = 100
    samples_per_epoch: int = 600_000
    batch_size: int = 4096
    lr: float = 2e-3
    reg: float = 1e-5
    eval_every: int = 10
    patience: int = 4
    eval_batch: int = 512
    seed: int = SEED
    split: str = "random"
    device: str = "auto"


def text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)): return ""
    if isinstance(value, list): return " ".join(text(x) for x in value)
    if isinstance(value, dict): return " ".join(f"{k} {text(v)}" for k, v in value.items())
    return str(value)


def encode_categories(values):
    mapping = {"<missing>": 0}
    result = np.zeros(len(values), dtype=np.int64)
    for index, value in enumerate(values):
        key = text(value).strip().lower() or "<missing>"
        if key not in mapping: mapping[key] = len(mapping)
        result[index] = mapping[key]
    return result, len(mapping)


def build_metadata():
    fields = ["item_id", "title", "main_category", "categories", "store", "features", "description",
              "details", "price", "average_rating", "rating_number"]
    meta = load_item_meta(fields)
    leaf = [x[-1] if isinstance(x, list) and x else "" for x in meta["categories"]]
    department = [x.get("Department", "") if isinstance(x, dict) else "" for x in meta["details"]]
    cat_arrays, sizes = [], []
    for values in (meta["main_category"], leaf, meta["store"], department):
        encoded, size = encode_categories(values); cat_arrays.append(encoded); sizes.append(size)
    price = np.log1p(np.maximum(meta["price"].fillna(0).to_numpy(np.float32), 0))
    average = meta["average_rating"].fillna(0).to_numpy(np.float32) / 5.0
    count = np.log1p(np.maximum(meta["rating_number"].fillna(0).to_numpy(np.float32), 0))
    title_len = np.array([len(text(x).split()) for x in meta["title"]], np.float32)
    feature_len = np.array([len(text(x).split()) for x in meta["features"]], np.float32)
    description_len = np.array([len(text(x).split()) for x in meta["description"]], np.float32)
    numeric = np.stack((price, average, count, np.log1p(title_len), np.log1p(feature_len), np.log1p(description_len)), axis=1)
    numeric = (numeric - numeric.mean(0)) / np.maximum(numeric.std(0), 1e-6)
    return np.stack(cat_arrays, axis=1), numeric.astype(np.float32), sizes


class MetadataTower(nn.Module):
    def __init__(self, config, category_sizes, categorical, numeric):
        super().__init__(); self.dim = config.dim
        self.user = nn.Embedding(N_USERS, config.dim)
        cat_dim = max(8, config.dim // 4)
        self.categories = nn.ModuleList([nn.Embedding(size, cat_dim) for size in category_sizes])
        self.item_id = nn.Embedding(N_ITEMS, config.dim)
        self.item_mlp = nn.Sequential(nn.Linear(len(category_sizes)*cat_dim + numeric.shape[1], 2*config.dim), nn.GELU(),
                                      nn.Dropout(.15), nn.Linear(2*config.dim, config.dim))
        self.register_buffer("categorical", torch.from_numpy(categorical).long())
        self.register_buffer("numeric", torch.from_numpy(numeric).float())
        nn.init.normal_(self.user.weight, std=.02); nn.init.normal_(self.item_id.weight, std=.02)

    def item_vectors(self, items=None):
        if items is None: items = torch.arange(N_ITEMS, device=self.numeric.device)
        parts = [embedding(self.categorical[items, column]) for column, embedding in enumerate(self.categories)]
        content = self.item_mlp(torch.cat(parts + [self.numeric[items]], dim=1))
        return F.normalize(self.item_id(items) + content, dim=1)

    def user_vectors(self, users): return F.normalize(self.user(users), dim=1)


def make_score(model, device):
    model.eval()
    with torch.no_grad(): items = model.item_vectors()
    def score(users):
        with torch.no_grad():
            u = model.user_vectors(torch.as_tensor(users, device=device, dtype=torch.long))
            return (u @ items.T).float().cpu().numpy()
    return score


def evaluate(model, train_part, validation, config, device):
    gt = gt_from_df(validation); users = np.fromiter(gt.keys(), dtype=np.int32)
    recs = topk_batched(make_score(model, device), users, to_csr(train_part), batch=config.eval_batch)
    return recall_at_k(recs, gt)


def fit(train_part, validation, config, fixed_epochs=None):
    seed_everything(config.seed); device = choose_device(config.device)
    categorical, numeric, sizes = build_metadata(); model = MetadataTower(config, sizes, categorical, numeric).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.reg)
    users_all = train_part["user_id"].to_numpy(np.int64); items_all = train_part["item_id"].to_numpy(np.int64)
    seen = user_item_sets(train_part); rng = np.random.default_rng(config.seed)
    epochs = fixed_epochs or config.epochs; best=(-1., epochs, None); stale=0
    print(f"[device] {device}"); print(f"[config] {json.dumps(asdict(config), ensure_ascii=False)}")
    for epoch in range(1, epochs+1):
        model.train(); started=time.time(); total=count=0
        indices = rng.choice(len(train_part), min(config.samples_per_epoch, len(train_part)), replace=False)
        rng.shuffle(indices)
        for start in range(0, len(indices), config.batch_size):
            idx=indices[start:start+config.batch_size]; u_np=users_all[idx]; p_np=items_all[idx]
            n_np=sample_unseen_items(u_np, seen, rng)
            u=torch.from_numpy(u_np).to(device); p=torch.from_numpy(p_np).to(device); n=torch.from_numpy(n_np).to(device)
            optimizer.zero_grad(set_to_none=True); uv=model.user_vectors(u)
            loss=F.softplus((uv*model.item_vectors(n)).sum(1)-(uv*model.item_vectors(p)).sum(1)).mean()
            loss.backward(); optimizer.step(); total+=float(loss)*len(idx); count+=len(idx)
        print(f"[epoch {epoch:03d}/{epochs}] loss={total/count:.4f} time={time.time()-started:.1f}s")
        if validation is not None and (epoch==1 or epoch%config.eval_every==0):
            result=evaluate(model, train_part, validation, config, device); print(f"[validation] epoch={epoch} Recall@20={result:.5f}")
            if result>best[0]: best=(result,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}); stale=0
            else:
                stale+=1
                if stale>=config.patience: print("[early-stop]"); break
    if best[2] is not None: model.load_state_dict(best[2])
    return model, device, best[1], best[0]


def parse_args():
    p=argparse.ArgumentParser()
    for name, typ, default in (("dim",int,64),("epochs",int,100),("samples-per-epoch",int,600000),("batch-size",int,4096),
                               ("lr",float,2e-3),("reg",float,1e-5),("eval-every",int,10),("patience",int,4),("eval-batch",int,512),("seed",int,SEED)):
        p.add_argument("--"+name,type=typ,default=default)
    p.add_argument("--split",choices=MODES,default="random"); p.add_argument("--device",default="auto")
    p.add_argument("--submit",action="store_true"); p.add_argument("--no-submit",action="store_true"); return p.parse_args()


def main():
    args=parse_args(); config=Config(**{k:v for k,v in vars(args).items() if k in Config.__dataclass_fields__})
    train=load_train(); train_part,validation=split_per_user(train,mode=config.split)
    print(f"[split] mode={config.split} train={len(train_part):,} validation={len(validation):,}")
    model,device,epoch,result=fit(train_part,validation,config)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True); path=OUTPUT_DIR/f"{datetime.now():%m%d_%H%M%S}_zobbo0408_metadata_tower_validation.pt"
    torch.save({"state_dict":model.state_dict(),"config":asdict(config),"epoch":epoch,"validation":result},path); print(f"[checkpoint] {path}")
    if args.submit:
        model,device,_,_=fit(train,None,config,fixed_epochs=epoch); users=load_test_users()
        recs=topk_batched(make_score(model,device),users,to_csr(train),batch=config.eval_batch)
        out=save_submission(recs,users,"zobbo0408_metadata_tower",seen=user_item_sets(train)); print(f"[submission] {out}")


if __name__=="__main__": main()
