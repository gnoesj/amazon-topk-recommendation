"""BM3 경량 구현 + 독립 후보 평가 (최상윤) — FREEDOM과 다른 자기지도학습 방식의 멀티모달 추천. 일반 방법론.

BM3 (Zhou et al., WWW 2023 "Bootstrap Latent Representations for Multi-modal Recommendation"):
  음성 표본(오답 샘플링) 없이, 같은 인코더 출력에 dropout을 건 '목표' 표현을 stop-gradient로 두고
  예측기(선형층)를 통과한 '온라인' 표현이 그것을 맞히도록 학습 (BYOL 방식). 관측된 (유저, 상품) 쌍마다
  유저↔상품 상호 예측 + 상품 텍스트 표현↔상품 ID 표현 정렬.
구현: 인코더 = LightGCN 2층(유저-상품 그래프, ID 임베딩 64차원), 텍스트 = bge-small 384차원 → 선형 투영 64차원.
  손실 = (1 − cos(p(u), sg(drop(i)))) + (1 − cos(p(i), sg(drop(u)))) + (1 − cos(p(t_i), sg(drop(i)))) + (1 − cos(p(i), sg(drop(t_i)))) + L2.
  점수 = p(u)·i + p(u)·t_i (논문 코드와 같은 형태).
학습: 그 fold 관측 이력, A 유저 이력 10%로 조기 종료(Recall@50, 평가 정답 미사용). 평가: candeval (B1 × fold 42·1·2),
  FREEDOM(실험 14·19 임베딩 기준·d128)과 상위 50 겹침, FREEDOM과 합친 후보 Recall.

    python .../sean237333_bm3.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sean237333_candeval as CE  # noqa: E402
import sean237333_exp14_freedom_feat as E14  # noqa: E402
import sean237333_exp19_frvar as X19  # noqa: E402
import sean237333_freedom as FR  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup  # noqa: E402

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402

DEV = "cuda"
P = dict(dim=64, layers=2, lr=1e-3, reg=1e-4, drop=0.3, batch=4096, max_epochs=200, eval_every=10, patience=5)
TOPN = 50


class BM3(nn.Module):
    def __init__(self, feat):
        super().__init__()
        self.Eu = nn.Embedding(N_USERS, P["dim"])
        self.Ei = nn.Embedding(N_ITEMS, P["dim"])
        nn.init.xavier_uniform_(self.Eu.weight)
        nn.init.xavier_uniform_(self.Ei.weight)
        self.feat = feat
        self.proj = nn.Linear(feat.shape[1], P["dim"])
        self.pred = nn.Linear(P["dim"], P["dim"])
        nn.init.xavier_normal_(self.pred.weight)

    def encode(self, Adj):
        x = torch.cat([self.Eu.weight, self.Ei.weight])
        out = [x]
        for _ in range(P["layers"]):
            x = torch.sparse.mm(Adj, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        return x[:N_USERS], x[N_USERS:], self.proj(self.feat)

    def scores(self, Adj, users):
        u, i, t = self.encode(Adj)
        pu = self.pred(u[users])
        return pu @ i.T + pu @ t.T


def cos_loss(a, b):
    return 1 - nn.functional.cosine_similarity(a, b.detach(), dim=-1).mean()


def train_bm3(fd, A, Et):
    tr = fd.tr
    rng = np.random.default_rng(2027)
    uu_all, ii_all = tr["user_id"].to_numpy(), tr["item_id"].to_numpy()
    hold = np.isin(uu_all, A) & (rng.random(len(tr)) < 0.1)
    uu = torch.from_numpy(uu_all[~hold]).to(DEV)
    ii = torch.from_numpy(ii_all[~hold]).to(DEV)
    vu = rng.choice(np.unique(uu_all[hold]), 5000, replace=False)
    vrow = pd.Series(np.arange(len(vu)), index=vu)
    hm = hold & np.isin(uu_all, vu)
    Gv = torch.zeros((len(vu), N_ITEMS), dtype=torch.bool, device=DEV)
    Gv[torch.from_numpy(vrow[uu_all[hm]].to_numpy()).to(DEV), torch.from_numpy(ii_all[hm]).to(DEV)] = True
    Xtr = sp.csr_matrix((np.ones(int((~hold).sum()), np.float32), (uu_all[~hold], ii_all[~hold])), shape=(N_USERS, N_ITEMS))
    seen_v = torch.from_numpy(Xtr[vu].toarray() > 0).to(DEV)
    nvt = Gv.sum(1).float()
    Adj = FR.ui_adj(uu, ii, N_USERS, N_ITEMS)
    torch.manual_seed(0)
    model = BM3(Et).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    drop = nn.Dropout(P["drop"])
    best, best_ep, best_state, bad = -1, 0, None, 0
    vu_t = torch.from_numpy(vu).to(DEV)
    for ep in range(1, P["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(uu), device=DEV)
        for a in range(0, len(perm), P["batch"]):
            b = perm[a:a + P["batch"]]
            U, I, T = model.encode(Adj)
            u, i, t = U[uu[b]], I[ii[b]], T[ii[b]]
            pu, pi, pt = model.pred(u), model.pred(i), model.pred(t)
            with torch.no_grad():
                tu, ti, tt = drop(u), drop(i), drop(t)
            loss = cos_loss(pu, ti) + cos_loss(pi, tu) + cos_loss(pt, ti) + cos_loss(pi, tt)
            loss = loss + P["reg"] * (u.pow(2).sum() + i.pow(2).sum()) / len(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % P["eval_every"]:
            continue
        model.eval()
        with torch.no_grad():
            S = model.scores(Adj, vu_t).masked_fill(seen_v, -torch.inf)
            top = torch.topk(S, 50, dim=1).indices
            rec = float(torch.gather(Gv, 1, top).sum() / torch.minimum(nvt, torch.tensor(50.0, device=DEV)).sum())
        log(f"    [BM3] 에폭 {ep}: 손실 {loss.item():.4f}, 검증 Recall@50 {rec:.4f}")
        if rec > best + 1e-5:
            best, best_ep, bad = rec, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    full = FR.ui_adj(torch.from_numpy(uu_all).to(DEV), torch.from_numpy(ii_all).to(DEV), N_USERS, N_ITEMS)
    log(f"  [BM3] fold {fd.o}: 가장 좋은 에폭 {best_ep}, 검증 Recall@50 {best:.4f}")
    return model, full


def main() -> None:
    t0 = time.time()
    A, *_ = setup()
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    Et = torch.from_numpy(FR.norm_rows(E_st).astype(np.float32)).to(DEV)
    acc, tops = None, {}
    for fd in CE.Folds():
        users = torch.from_numpy(fd.users).to(DEV)
        model, full = train_bm3(fd, A, Et)
        with torch.no_grad():
            S = {"BM3": model.scores(full, users)}
        for nm, emb in (("FREEDOM", E14.fold_embed(fd.o, None, None, None)), ("FREEDOM-d128", X19.var_embed("d128", fd.o, None, None, None, {}, 90))):
            S[nm] = emb["U"][torch.from_numpy(fd.users)].to(DEV).float() @ emb["I"].to(DEV).float().T
        # 합친 후보: BM3 상위 50 ∪ FREEDOM 상위 50 (유저 안 순위 평균으로 점수화)
        rk = {k: torch.argsort(torch.argsort(-v.masked_fill(fd.seen, -torch.inf), dim=1), dim=1).float() for k, v in S.items()}
        S["BM3+FREEDOM 순위평균"] = -(rk["BM3"] + rk["FREEDOM"])
        for nm, s in S.items():
            acc = CE.evaluate(nm, s, fd, acc)
            tops.setdefault(nm, []).append(torch.topk(s.float().masked_fill(fd.seen, -torch.inf), TOPN, dim=1).indices.cpu())
        del model, full, S, rk
        torch.cuda.empty_cache()
        log(f"  fold {fd.o} 완료 ({time.time() - t0:.0f}s)")
    CE.report(acc, "bm3")
    for a in ("BM3", "FREEDOM-d128"):
        ov = np.mean([np.mean([len(set(x.tolist()) & set(y.tolist())) / TOPN for x, y in zip(ta, tb)])
                      for ta, tb in zip(tops[a], tops["FREEDOM"])])
        log(f"  {a}와 FREEDOM 상위 {TOPN} 겹침 {ov:.3f}")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
