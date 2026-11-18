"""후보 생성 모델 독립 평가 도구 (최상윤) — 랭커·feature 재생성 없이 새 후보 모델을 기존 후보(V3, 유저당 647개)와 비교.

평가 유저: B1 × fold 42·1·2 (실험 8·9와 같음). 모델은 각 fold의 관측 이력(tr, 90%)만으로 학습해야 함 (숨김 10% 사용 금지).
지표 (이미 본 상품 제외 후 상위 N개):
  단독 Recall@N (N=20·50·100·200, 분모 = 유저별 min(|GT|, N)의 합. N=20이면 공식 지표와 같은 정의)
  기존 후보와 겹침(상위 N개 중 기존 후보 비율), 기존 후보에 없는 새 정답 수, 합집합 후보 Recall,
  새 후보 1,000개당 새 정답 (기존 후보 전체 밀도와 비교), 이력 길이별·상품 인기도별 새 정답.

사용:
    from sean237333_candeval import Folds, evaluate
    for fd in Folds():           # fold별 tr, B1 정답, 기존 후보 마스크 (GPU)
        S = model_scores(fd)     # (B1 유저 수, N_ITEMS) torch 텐서, 클수록 추천
        acc = evaluate("name", S, fd, acc)
    report(acc)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ranker as R  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup, split_b  # noqa: E402

from src.config import K, N_ITEMS, N_USERS, OUTPUT_DIR  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

DEV = "cuda"
FOLDS = (42, 1, 2)
NS = (20, 50, 100, 200)
HIST_BINS = [10, 12, 14, 18, 25, 40, 10_000]
HIST_LABELS = ["11-12", "13-14", "15-18", "19-25", "26-40", "41+"]
POP_BINS = [0, 19, 49, 99, 10**9]
POP_LABELS = ["5-19", "20-49", "50-99", "100+"]


def cand_pairs(o, A, users):
    """기존 후보 (B1 유저) — 처음 한 번 B 절반 파일에서 뽑아 작은 npz로 저장."""
    p = OUTPUT_DIR / f"sean237333_candB1_o{o}.npz"
    if not p.exists():
        F = pd.read_pickle(R.halves(o, None, A)[1])[["user_id", "item_id", "src"]]
        F = F[np.isin(F["user_id"].to_numpy(), users)]
        np.savez(p, u=F["user_id"].to_numpy(np.int64), i=F["item_id"].to_numpy(np.int64), src=F["src"].to_numpy(np.int64))
        del F
    z = np.load(p)
    return z["u"], z["i"], z["src"]


class FoldData:
    def __init__(self, o, tr, va, users, A):
        self.o, self.tr, self.users = o, tr, users
        self.row = pd.Series(np.arange(len(users)), index=users)
        X = sp.csr_matrix((np.ones(len(tr), np.float32), (tr["user_id"], tr["item_id"])), shape=(N_USERS, N_ITEMS))
        X.data[:] = 1
        self.X = X                                   # 전체 유저 관측 이력 (학습용)
        self.pop = np.asarray(X.sum(0)).ravel()      # 이 fold 관측 이력 기준 구매 수
        self.seen = torch.from_numpy(X[users].toarray() > 0).to(DEV)
        va = va[va["user_id"].isin(users)]
        self.G = torch.zeros((len(users), N_ITEMS), dtype=torch.bool, device=DEV)
        self.G[torch.from_numpy(self.row[va["user_id"]].to_numpy()).to(DEV),
               torch.from_numpy(va["item_id"].to_numpy().astype(np.int64)).to(DEV)] = True
        u, i, _ = cand_pairs(o, A, users)
        self.C = torch.zeros_like(self.G)
        self.C[torch.from_numpy(self.row[u].to_numpy()).to(DEV), torch.from_numpy(i).to(DEV)] = True
        self.n_gt = self.G.sum(1).float()
        self.hist = np.asarray(X[users].sum(1)).ravel()
        self.hbin = pd.cut(pd.Series(self.hist), HIST_BINS, labels=HIST_LABELS).to_numpy()
        self.pbin = torch.from_numpy(np.digitize(self.pop, POP_BINS[1:-1], right=True)).to(DEV)  # 0..3


def Folds():
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    users = np.sort(B1)
    train = load_train()
    for o in FOLDS:
        t = time.time()
        tr, va = split_per_user(train, seed=o)
        fd = FoldData(o, tr, va, users, A)
        log(f"[fold {o}] 준비: 유저 {len(users):,}, 정답 {int(fd.G.sum()):,}, 기존 후보 {int(fd.C.sum()):,} ({time.time() - t:.0f}s)")
        yield fd
        del fd
        torch.cuda.empty_cache()


def evaluate(name, S, fd, acc=None):
    """S: (유저, 아이템) 점수. acc(누적 dict)에 이 fold 결과를 더해 돌려줌."""
    acc = acc if acc is not None else {}
    a = acc.setdefault(name, {"fold": 0, "base_gt": 0, "base_in": 0, "base_n": 0, "hist": {}, "pop": {}})
    a["fold"] += 1
    a["base_gt"] += int(fd.G.sum())
    a["base_in"] += int((fd.G & fd.C).sum())
    a["base_n"] += int(fd.C.sum())
    S = S.float().masked_fill(fd.seen, -torch.inf)
    top = torch.topk(S, max(NS), dim=1).indices
    g = torch.gather(fd.G, 1, top)
    c = torch.gather(fd.C, 1, top)
    new = g & ~c
    for n in NS:
        r = a.setdefault(n, {"hit": 0.0, "den": 0.0, "inC": 0, "new": 0, "added": 0})
        r["hit"] += float(g[:, :n].sum())
        r["den"] += float(torch.minimum(fd.n_gt, torch.tensor(float(n), device=DEV)).sum())
        r["inC"] += int(c[:, :n].sum())
        r["new"] += int(new[:, :n].sum())
        r["added"] += int((~c[:, :n]).sum())
    # 이력 길이별·인기도별 (N=50 기준 새 정답 / 단독 적중)
    n = 50
    nw, gg = new[:, :n].sum(1).cpu().numpy(), g[:, :n].sum(1).cpu().numpy()
    ngt = fd.n_gt.cpu().numpy()
    for lab in HIST_LABELS:
        m = fd.hbin == lab
        h = a["hist"].setdefault(lab, [0, 0, 0])
        h[0] += int(ngt[m].sum())
        h[1] += int(gg[m].sum())
        h[2] += int(nw[m].sum())
    pb = fd.pbin[top[:, :n]]
    for j, lab in enumerate(POP_LABELS):
        p = a["pop"].setdefault(lab, [0, 0, 0])
        p[0] += int((fd.G & (fd.pbin == j)[None, :]).sum())
        p[1] += int((g[:, :n] & (pb == j)).sum())
        p[2] += int((new[:, :n] & (pb == j)).sum())
    return acc


def report(acc, tag):
    rows, hrows, prows = [], [], []
    for name, a in acc.items():
        base_rec = a["base_in"] / a["base_gt"]
        dens = a["base_in"] / a["base_n"] * 1000
        for n in NS:
            r = a[n]
            rows.append({"model": name, "N": n, "단독 Recall@N": r["hit"] / r["den"],
                         "기존 후보와 겹침": r["inC"] / (r["inC"] + r["added"]),
                         "새 정답": r["new"], "합집합 후보 Recall": base_rec + r["new"] / a["base_gt"],
                         "새 후보 1천개당 새 정답": r["new"] / max(r["added"], 1) * 1000, "기존 밀도": dens})
        for lab, (ng, hit, nw) in a["hist"].items():
            hrows.append({"model": name, "이력": lab, "정답": ng, "단독 적중@50": hit, "새 정답@50": nw,
                          "새 정답/정답": nw / max(ng, 1)})
        for lab, (ng, hit, nw) in a["pop"].items():
            prows.append({"model": name, "인기도": lab, "정답": ng, "단독 적중@50": hit, "새 정답@50": nw})
    D = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    log(f"== 후보 독립 평가 ({tag}, B1 × fold {len(FOLDS)}개)\n" + D.round(4).to_string(index=False))
    log("== 이력 길이별 (N=50)\n" + pd.DataFrame(hrows).pivot(index="이력", columns="model", values="새 정답@50").to_string())
    log("== 인기도별 (N=50) 새 정답\n" + pd.DataFrame(prows).pivot(index="인기도", columns="model", values="새 정답@50").to_string())
    D.to_csv(OUTPUT_DIR / f"sean237333_candeval_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(hrows).to_csv(OUTPUT_DIR / f"sean237333_candeval_{tag}_hist.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prows).to_csv(OUTPUT_DIR / f"sean237333_candeval_{tag}_pop.csv", index=False, encoding="utf-8-sig")
    return D
