"""실험 26 (최상윤) — 교차 인코더 재정렬: V10 상위 N 후보를 Qwen3-Reranker-0.6B로 다시 점수 매겨 섞기. 일반 방법론.

지금까지 팀의 텍스트 활용은 모두 '따로 임베딩한 뒤 유사도'(bi-encoder). 교차 인코더는 (유저 이력 텍스트, 후보 상품 텍스트)를
한 입력으로 넣어 관련성을 직접 판단 → 정보 처리 방식이 다름. 모델: Qwen3-Reranker-0.6B (공개 범용, Apache 2.0) —
입력은 제공된 상품 메타데이터와 그 fold 관측 이력뿐 (대회 규칙 4번 범위).
  질의(유저): 관측 이력 중 최근 10개 상품명 (최신순, 각 60자)
  문서(후보): 상품명 | 카테고리 | 브랜드 | 특징 (gpu.item_texts, 200자)
  점수: 마지막 위치에서 'yes' vs 'no' 로짓 차이 (모델 카드 방식)
평가: B1 × fold 42·1·2 + 독립 3·4·5, 후보 = V10 로컬 점수(실험 24 저장 예측: 0.6·XGBoost 'all' + 0.4·mlpXall) 상위 N.
  결합: 유저 안 z점수 — z(V10 로짓) + w·z(재정렬 점수), w 격자, B1 반분 교차 선택. 기준 = V10 로컬 그대로.

    python .../sean237333_exp26_rerank.py --bench      # 속도만
    python .../sean237333_exp26_rerank.py --topn 40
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

import gpu  # noqa: E402
import sean237333_exp24_sys3mlp as X24  # noqa: E402
from gnoesj_features import log  # noqa: E402
from sean237333_exp3 import paired  # noqa: E402
from sean237333_local import hits, setup, split_b  # noqa: E402

from src.config import K, OUTPUT_DIR  # noqa: E402
from src.data import load_item_meta, load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

MODEL = "Qwen/Qwen3-Reranker-0.6B"
PDIR = X24.PDIR
INSTRUCT = "Given a customer's recent purchases on an online fashion store, judge whether the customer would also buy this product"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
          "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
WS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


class Reranker:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        W = self.model.get_output_embeddings().weight
        self.w_yn = (W[self.yes] - W[self.no]).detach()   # 마지막 위치에서 yes·no 두 단어 로짓 차이만 계산 (전체 어휘 로짓 생략)

    @torch.no_grad()
    def score(self, queries, docs, batch=128, max_len=384):
        texts = [f"{PREFIX}<Instruct>: {INSTRUCT}\n<Query>: {q}\n<Document>: {d}{SUFFIX}" for q, d in zip(queries, docs)]
        order = np.argsort([len(t) for t in texts])
        out = np.empty(len(texts), np.float32)
        for a in range(0, len(texts), batch):
            idx = order[a:a + batch]
            enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            h = self.model.model(**enc).last_hidden_state[:, -1, :]
            out[idx] = (h @ self.w_yn).float().cpu().numpy()
        return out


def user_queries(tr, titles, users):
    t = tr[tr["user_id"].isin(users)].sort_values(["user_id", "timestamp"], ascending=[True, False])
    q = t.groupby("user_id")["item_id"].apply(lambda s: "; ".join(titles[j][:60] for j in s.to_numpy()[:10]))
    return q.to_dict()


def zscore_within(u, x):
    s = pd.Series(x)
    g = s.groupby(u)
    return ((s - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-6)).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=40)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--users", type=int, default=0, help="B1 중 일부 유저만 (시험 평가, 0 = 전체)")
    args = ap.parse_args()
    t0 = time.time()
    meta = load_item_meta(["title"])
    titles = meta["title"].fillna("").tolist()
    docs_all = [d[:200] for d in gpu.item_texts()]
    rr = Reranker()
    log(f"재정렬 모델 준비 ({time.time() - t0:.0f}s, GPU {torch.cuda.max_memory_allocated() / 1e9:.1f}GB)")
    A, _, usB, _, _, _ = setup()
    B1, _ = split_b(usB)
    if args.users:
        B1 = np.sort(np.random.default_rng(5).choice(B1, args.users, replace=False))
        log(f"시험 평가: B1 중 {len(B1):,}명")
    train = load_train()
    if args.bench:
        tr = split_per_user(train, seed=42)[0]
        us = B1[:50]
        q = user_queries(tr, titles, us)
        qs, ds = [q[int(x)] for x in us for _ in range(40)], [docs_all[j] for j in range(len(us) * 40)]
        t = time.time()
        rr.score(qs, ds)
        log(f"속도: {len(qs) / (time.time() - t):.0f}쌍/초 (2,000쌍)")
        return
    res = {}
    for o in (42, 1, 2, 3, 4, 5):
        t = time.time()
        z = np.load(PDIR / f"keys_o{o}.npz")
        u, i = z["u"], z["i"]
        v10 = 0.6 * np.load(PDIR / f"o{o}_all.npy") + 0.4 * np.load(PDIR / f"o{o}_mlpXall.npy")
        keep = np.isin(u, B1)
        u, i, v10 = u[keep], i[keep], v10[keep]
        o_ = np.lexsort((-v10, u))
        uo = u[o_]
        first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
        pos = np.arange(len(uo)) - np.repeat(first, np.diff(np.r_[first, len(uo)]))
        sel = o_[pos < args.topn]
        su, si, sv = u[sel], i[sel], v10[sel]
        cache = PDIR / f"o{o}_rerank_top{args.topn}_u{args.users}.npy"
        if cache.exists():
            rs = np.load(cache)
        else:
            tr = split_per_user(train, seed=o)[0]
            q = user_queries(tr, titles, np.unique(su))
            rs = rr.score([q.get(int(x), "") for x in su], [docs_all[j] for j in si])
            np.save(cache, rs)
        gt = gt_from_df(split_per_user(train, seed=o)[1])
        gt1 = {x: gt.get(x, set()) for x in B1}
        grp = "주" if o in (42, 1, 2) else "독립"
        r = res.setdefault(grp, {"den": np.zeros(len(B1))})
        r["den"] += np.array([min(len(gt1[x]), K) for x in B1], np.float64)
        lv = np.log(np.clip(sv, 1e-7, 1) / np.clip(1 - sv, 1e-7, 1))
        zv, zr = zscore_within(su, lv), zscore_within(su, rs)
        for w in WS:
            r[w] = r.get(w, 0) + hits(su, si, zv + w * zr, gt1, B1)
        r["재정렬 단독"] = r.get("재정렬 단독", 0) + hits(su, si, rs, gt1, B1)
        log(f"  fold {o}: 후보 {len(su):,}쌍 ({time.time() - t:.0f}s) | V10 {r[0.0].sum() / r['den'].sum():.5f}, "
            + ", ".join(f"w={w:g} {r[w].sum() / r['den'].sum():.5f}" for w in WS[1:]) + f", 재정렬 단독 {r['재정렬 단독'].sum() / r['den'].sum():.5f} (누적)")
    tot = {k: res["주"][k] + res["독립"][k] for k in res["주"]}
    half = np.random.default_rng(11).random(len(B1)) < 0.5
    for grp, r in list(res.items()) + [("fold 6개", tot)]:
        den = r["den"]
        log(f"== [{grp}] " + ", ".join(f"w={w:g} {r[w].sum() / den.sum():.5f}" for w in WS) + f", 재정렬 단독 {r['재정렬 단독'].sum() / den.sum():.5f}")
        pick = {nm: max(WS, key=lambda w: r[w][mm].sum() / den[mm].sum()) for nm, mm in (("앞", half), ("뒤", ~half))}
        hc = np.where(half, r[pick["뒤"]], r[pick["앞"]])
        paired(f"[{grp}] 재정렬 결합 교차 선택 {pick} − V10", hc, r[0.0], den)
        for w in (0.05, 0.1, 0.2):
            paired(f"[{grp}] w={w:g} − V10", r[w], r[0.0], den)
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
