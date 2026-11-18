"""실험 13 (최상윤) — 메타데이터를 결합한 집합 기반 Masked Item Prediction을 독립 후보 생성 모델로 평가.

가설(확정 아님): test 정답이 유저 이력에서 무작위로 빠진 상품이라면, 관측 이력의 일부를 매번 새로 가리고
                그 상품을 맞히도록 학습하는 것이 실제 문제와 같은 형태다.
모델 (위치 정보 없음 — 빠진 상품의 위치를 안다고 가정하지 않음):
  상품 표현 e_i = ID 임베딩 + 텍스트(bge) 투영 + 세부 카테고리 임베딩 + 브랜드 임베딩   (조건 id: ID 임베딩만)
  유저 표현 h   = MLP(가리지 않은 이력 상품 e_i의 평균)
  점수          = h · o_i + b_i,  o_i = 출력 ID 임베딩 + 텍스트 투영 (조건 id: 출력 ID 임베딩만)
  학습: 매 에폭 유저마다 관측 이력의 20%를 무작위로 가리고, 가린 상품에 대한 다항 로그우도
        (가리지 않은 상품은 후보에서 제외). Mult-VAE·EASE와 다른 점: 가림 복원을 직접 학습, 상품 정보 공유.
조기 종료: A 유저 이력 10%를 떼어 Recall@50 (평가 유저·정답 미사용). 평가: sean237333_candeval (B1 × fold 3개).

    python .../sean237333_masked.py [--conds id meta]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sean237333_candeval as CE  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402

DEV = "cuda"
P = dict(dim=128, mask=0.2, lr=1e-3, wd=1e-5, batch=512, max_epochs=200, eval_every=5, patience=4, dropout=0.2)


class SetModel(nn.Module):
    def __init__(self, meta, use_meta):
        super().__init__()
        d = P["dim"]
        self.use_meta = use_meta
        self.inp = nn.Embedding(N_ITEMS + 1, d, padding_idx=N_ITEMS)   # 마지막 = 패딩
        self.out = nn.Embedding(N_ITEMS, d)
        self.bias = nn.Parameter(torch.zeros(N_ITEMS))
        nn.init.normal_(self.inp.weight, std=0.05)
        nn.init.normal_(self.out.weight, std=0.05)
        if use_meta:
            self.text = meta["text"]                      # (N_ITEMS, 384) 고정
            self.t_in, self.t_out = nn.Linear(self.text.shape[1], d), nn.Linear(self.text.shape[1], d)
            self.leaf = nn.Embedding(int(meta["leaf"].max()) + 2, d)
            self.store = nn.Embedding(int(meta["store"].max()) + 2, d)
            self.leaf_id, self.store_id = meta["leaf"], meta["store"]
        self.enc = nn.Sequential(nn.Dropout(P["dropout"]), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def item_in(self):
        e = self.inp.weight[:N_ITEMS]
        if self.use_meta:
            e = e + self.t_in(self.text) + self.leaf(self.leaf_id) + self.store(self.store_id)
        return torch.cat([e, torch.zeros(1, e.shape[1], device=e.device)])

    def item_out(self):
        o = self.out.weight
        return o + self.t_out(self.text) if self.use_meta else o

    def forward(self, seq):
        """seq: (B, L) 상품 번호, 패딩 = N_ITEMS. 반환: (B, N_ITEMS) 점수."""
        E = self.item_in()[seq]
        m = (seq != N_ITEMS).float().unsqueeze(-1)
        h = (E * m).sum(1) / m.sum(1).clamp(min=1)
        h = self.enc(h)
        return h @ self.item_out().T + self.bias


def pad(lists, L=None):
    L = L or max(len(x) for x in lists)
    out = np.full((len(lists), L), N_ITEMS, np.int64)
    for j, x in enumerate(lists):
        out[j, :len(x)] = x[:L]
    return torch.from_numpy(out).to(DEV)


def train_model(cond, fd, A, meta):
    tr = fd.tr
    rng = np.random.default_rng(2027)
    uu, ii = tr["user_id"].to_numpy(), tr["item_id"].to_numpy()
    hold = np.isin(uu, A) & (rng.random(len(tr)) < 0.1)
    hist = pd.Series(ii[~hold]).groupby(uu[~hold]).apply(np.array)
    users = hist.index.to_numpy()
    seqs = list(hist.to_numpy())
    vu = rng.choice(np.unique(uu[hold]), 5000, replace=False)
    vrow = pd.Series(np.arange(len(vu)), index=vu)
    hm = hold & np.isin(uu, vu)
    Gv = torch.zeros((len(vu), N_ITEMS), dtype=torch.bool, device=DEV)
    Gv[torch.from_numpy(vrow[uu[hm]].to_numpy()).to(DEV), torch.from_numpy(ii[hm]).to(DEV)] = True
    vseq = pad([hist[u] for u in vu])
    nvt = Gv.sum(1).float()

    model = SetModel(meta, cond == "meta").to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=P["wd"])
    best, best_ep, best_state, bad = -1, 0, None, 0
    for ep in range(1, P["max_epochs"] + 1):
        model.train()
        order = rng.permutation(len(users))
        tot = 0.0
        for a in range(0, len(order), P["batch"]):
            idx = order[a:a + P["batch"]]
            keep_l, tgt_u, tgt_i = [], [], []
            for j, k in enumerate(idx):
                s = seqs[k]
                m = rng.random(len(s)) < P["mask"]
                if not m.any():
                    m[rng.integers(len(s))] = True
                if m.all():
                    m[rng.integers(len(s))] = False
                keep_l.append(s[~m])
                tgt_u.append(np.full(m.sum(), j))
                tgt_i.append(s[m])
            seq = pad(keep_l)
            logits = model(seq)
            kept = torch.zeros_like(logits, dtype=torch.bool)
            rows = torch.arange(len(idx), device=DEV).unsqueeze(1).expand_as(seq)
            valid = seq != N_ITEMS
            kept[rows[valid], seq[valid]] = True
            logp = torch.log_softmax(logits.masked_fill(kept, -1e9), dim=1)
            tu = torch.from_numpy(np.concatenate(tgt_u)).to(DEV)
            ti = torch.from_numpy(np.concatenate(tgt_i)).to(DEV)
            loss = -logp[tu, ti].sum() / len(idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % P["eval_every"]:
            continue
        model.eval()
        with torch.no_grad():
            S = model(vseq)
            rows = torch.arange(len(vu), device=DEV).unsqueeze(1).expand_as(vseq)
            valid = vseq != N_ITEMS
            S[rows[valid], vseq[valid]] = -torch.inf
            top = torch.topk(S, 50, dim=1).indices
            rec = float(torch.gather(Gv, 1, top).sum() / torch.minimum(nvt, torch.tensor(50.0, device=DEV)).sum())
        log(f"    [{cond}] 에폭 {ep}: 손실 {tot / len(users):.3f}, 검증 Recall@50 {rec:.4f}")
        if rec > best + 1e-5:
            best, best_ep, bad = rec, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    log(f"  [{cond}] fold {fd.o}: 가장 좋은 에폭 {best_ep}, 검증 Recall@50 {best:.4f}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["id", "meta"])
    ap.add_argument("--tag", default="masked")
    args = ap.parse_args()
    t0 = time.time()
    A, *_ = setup()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    meta = {"text": torch.from_numpy(E).to(DEV),
            "leaf": torch.from_numpy(np.where(M["leaf"] >= 0, M["leaf"], M["leaf"].max() + 1).astype(np.int64)).to(DEV),
            "store": torch.from_numpy(np.where(M["store"] >= 0, M["store"], M["store"].max() + 1).astype(np.int64)).to(DEV)}
    acc = None
    for fd in CE.Folds():
        hist = fd.tr.groupby("user_id")["item_id"].apply(np.array)
        bseq = pad([hist[u] for u in fd.users])
        for cond in args.conds:
            t = time.time()
            model = train_model(cond, fd, A, meta)
            with torch.no_grad():
                S = torch.cat([model(bseq[a:a + 1024]) for a in range(0, len(bseq), 1024)])
            torch.save(S.half().cpu(), OUTPUT_DIR / f"sean237333_{args.tag}_{cond}_o{fd.o}.pt")
            acc = CE.evaluate(f"Masked-{cond}", S, fd, acc)
            log(f"  [{cond}] fold {fd.o} 평가 완료 ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
            del model, S
            torch.cuda.empty_cache()
    CE.report(acc, args.tag)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
