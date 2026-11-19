"""FREEDOM 개선 1차 거름 (최상윤) — 설정별 단독 후보 평가 (실험 12와 같은 방식). 일반 방법론 개선(순서 정보 미사용).

기준: 실험 12/14의 text+attr (k=10, 텍스트·속성 그래프 0.5/0.5, 유저-상품 2층, 상품 그래프 1단계, dim 64).
torch 시드를 고정하지 않은 원래 코드라 같은 설정도 실행마다 조금 다름 → 기준을 두 번 돌려 잡음 크기를 같이 잼.
변형 (한 번에 하나만 바꿈):
  k5 / k20          : 상품 kNN 연결 수
  attr75 / text75   : 그래프 결합 비중 (텍스트 0.25·속성 0.75 / 텍스트 0.75·속성 0.25)
  ig2               : 상품 그래프 전파 2단계 (Ig·E + Ig²·E)
  L1 / L3           : 유저-상품 그래프 전파 깊이
  d128              : 임베딩 차원 128
지표: candeval (단독 Recall@N, 새 정답, 새 후보 밀도) + 기준(text+attr 1회차)과의 상위 50 겹침.
평가: B1 × fold 42·1·2, 학습은 각 fold 관측 이력, 조기 종료는 A 유저 이력 10% (평가 정답 미사용).

    python .../sean237333_freedom_v2.py [--vars base base2 k5 ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sean237333_candeval as CE  # noqa: E402
import sean237333_freedom as FR  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_local import setup  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402

DEV = FR.DEV
BASE_P = dict(FR.P)
VARS = {
    "base": {}, "base2": {},
    "k5": {"knn": 5}, "k20": {"knn": 20},
    "attr75": {"mix": 0.25}, "text75": {"mix": 0.75},
    "ig2": {"ig_layers": 2},
    "L1": {"layers": 1}, "L3": {"layers": 3},
    "d128": {"dim": 128},
}
TOPN = 50


class Freedom2(FR.Freedom):
    ig_layers = 1

    def forward(self, Adj):
        x = torch.cat([self.Eu.weight, self.Ei.weight])
        out = [x]
        for _ in range(FR.P["layers"]):
            x = torch.sparse.mm(Adj, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        u, i = x[:self.n_u], x[self.n_u:]
        if self.Ig is not None:
            h = self.Ei.weight
            for _ in range(self.ig_layers):
                h = torch.sparse.mm(self.Ig, h)
                i = i + h
        return u, i


def graphs_for(M, E_st, k, mix, cache):
    key = (k, mix)
    if key not in cache:
        Et = torch.from_numpy(FR.norm_rows(E_st).astype(np.float32)).to(DEV)
        text_sim = Et @ Et.T
        attr = torch.zeros_like(text_sim)
        for col, w in (("leaf", 1.0), ("store", 1.0), ("cat2", 0.5), ("dept", 0.25)):
            a = torch.from_numpy(M[col].astype(np.int64)).to(DEV)
            attr += w * ((a[:, None] == a[None, :]) & (a[:, None] >= 0)).float()
        attr += 0.1 * text_sim
        g = (mix * FR.knn_graph(text_sim, k) + (1 - mix) * FR.knn_graph(attr, k)).coalesce()
        del text_sim, attr
        torch.cuda.empty_cache()
        cache[key] = (g, Et)
    return cache[key]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vars", nargs="+", default=list(VARS))
    args = ap.parse_args()
    t0 = time.time()
    A, *_ = setup()
    M = pd.read_pickle(OUTPUT_DIR / "gnoesj_meta_arrays.pkl")
    E_st = np.load(OUTPUT_DIR / "gnoesj_item_st_bge-small-en-v1.5.npy").astype(np.float32)
    FR.Freedom = Freedom2
    gcache, acc, tops = {}, None, {}
    for fd in CE.Folds():
        users = torch.from_numpy(fd.users).to(DEV)
        for v in args.vars:
            t = time.time()
            cfg = VARS[v]
            FR.P.clear()
            FR.P.update(BASE_P)
            FR.P.update({k: x for k, x in cfg.items() if k in BASE_P})
            Freedom2.ig_layers = cfg.get("ig_layers", 1)
            g, Et = graphs_for(M, E_st, cfg.get("knn", 10), cfg.get("mix", 0.5), gcache)
            U, I = FR.train_model("text+attr", fd, A, {"text+attr": g}, Et)
            S = U[users] @ I.T
            acc = CE.evaluate(f"FREEDOM-{v}", S, fd, acc)
            tops.setdefault(v, []).append(torch.topk(S.masked_fill(fd.seen, -torch.inf), TOPN, dim=1).indices.cpu())
            torch.save({"U": U.cpu(), "I": I.cpu()}, OUTPUT_DIR / f"sean237333_frv2_{v}_o{fd.o}.pt")
            log(f"  [{v}] fold {fd.o} ({time.time() - t:.0f}s, 누적 {time.time() - t0:.0f}s)")
            del U, I, S
            torch.cuda.empty_cache()
    D = CE.report(acc, "freedom_v2")
    ref = "base" if "base" in tops else args.vars[0]
    ov = {v: float(np.mean([np.mean([len(set(a.tolist()) & set(b.tolist())) / TOPN for a, b in zip(ta, tb)])
                            for ta, tb in zip(tops[v], tops[ref])])) for v in tops}
    log(f"== 기준({ref})과 상위 {TOPN} 겹침: " + ", ".join(f"{v} {x:.3f}" for v, x in ov.items()))
    log(f"완료 ({time.time() - t0:.0f}s)")
    FR.P.clear()
    FR.P.update(BASE_P)
    return D


if __name__ == "__main__":
    main()
