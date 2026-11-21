"""[V11 1단계] FREEDOM 학습 목적: BPR(V10) vs sampled softmax — 단일 모델 비교 (fold 42) — 담당: kwonyeonghun (권영훈)

같은 그래프·같은 구조에서 학습 목적만 바꿈. 에폭은 각자 A 유저(랭커 학습 쪽)의 숨긴 정답으로 Recall@50을 재서 고름
(10 에폭마다, 3번 연속 개선 없으면 중단). 평가는 B 유저(18,022명):
  Recall@20·@50·@100, 비인기 상품(로컬 train 구매 50회 이하) 정답의 Recall@100,
  V10 후보(유저당 약 647개) 밖에서 상위 50·100 안에 찾은 새 정답 수.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import features  # noqa: E402,F401  (src/·gnoesj_base 경로 설정)
import gpu  # noqa: E402
from freedom import FreedomModel, item_graph  # noqa: E402
from gnoesj_features import load_meta_arrays, log  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.metrics import gt_from_df  # noqa: E402
from src.split import split_per_user  # noqa: E402

CONFIGS = {"BPR (V10)": dict(loss="bpr"), "SSM τ=0.1": dict(loss="ssm", tau=0.1), "SSM τ=0.2": dict(loss="ssm", tau=0.2)}
if len(sys.argv) > 1:  # 추가 온도만: python ssm_check.py 0.3 0.5  (BPR 기준은 같은 실행에서 다시 학습)
    CONFIGS = {"BPR (V10)": dict(loss="bpr"), **{f"SSM τ={t}": dict(loss="ssm", tau=float(t)) for t in sys.argv[1:]}}


def topn(fm, users, n, U, I):
    out = []
    for s in range(0, len(users), 4096):
        out.append(torch.topk(fm.scores(users[s:s + 4096], U, I), n, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def main():
    t0 = time.time()
    tr, va = split_per_user(load_train(), seed=SEED)
    gt = gt_from_df(va)
    users = np.array(sorted(gt))
    A = np.sort(np.random.default_rng(0).choice(users, len(users) // 2, replace=False))
    B = np.array(sorted(set(users.tolist()) - set(A.tolist())))
    Av = np.sort(np.random.default_rng(5).choice(A, 6000, replace=False))
    pop = np.bincount(tr["item_id"], minlength=N_ITEMS)
    u, i = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")  # V9·V10 후보 (fold 42 B 유저)
    cand = set((u.astype(np.int64) * 100000 + i).tolist())
    E_st = gpu.load_st_embeddings()
    G = item_graph(load_meta_arrays(), E_st)

    def rec_at(top, us, k):
        h = d = 0
        for t, x in zip(top, us):
            h += len(set(t[:k].tolist()) & gt[x])
            d += min(len(gt[x]), k)
        return h / d

    rows = {}
    for name, kw in CONFIGS.items():
        t = time.time()
        fm = FreedomModel(tr, E_st, G, **kw)
        best, best_ep, state, bad = -1, 0, None, 0
        while fm.ep < 300:
            fm.train_epochs(10)
            U, I = fm.embeddings()
            r = rec_at(topn(fm, Av, 50, U, I), Av, 50)
            if r > best + 1e-5:
                best, best_ep, bad, state = r, fm.ep, 0, copy.deepcopy(fm.m.state_dict())
            else:
                bad += 1
                if bad >= 3:
                    break
        fm.m.load_state_dict(state)
        U, I = fm.embeddings()
        top = topn(fm, B, 100, U, I)
        tail_h = tail_d = new50 = new100 = 0
        for tp, x in zip(top, B):
            g = gt[x]
            gl = {j for j in g if pop[j] <= 50}
            tail_h += len(set(tp.tolist()) & gl)
            tail_d += len(gl)
            for rank, j in enumerate(tp.tolist()):
                if j in g and (x * 100000 + j) not in cand:
                    new100 += 1
                    new50 += rank < 50
        rows[name] = (best_ep, best, rec_at(top, B, 20), rec_at(top, B, 50), rec_at(top, B, 100), tail_h / tail_d, new50, new100)
        log(f"{name}: 에폭 {best_ep} (A Recall@50 {best:.5f}) | B Recall@20 {rows[name][2]:.5f}, @50 {rows[name][3]:.5f}, "
            f"@100 {rows[name][4]:.5f} | 비인기(≤50회) @100 {rows[name][5]:.4f} | 후보 밖 새 정답 @50 {new50}, @100 {new100} "
            f"({time.time() - t:.0f}s, GPU 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB)")
        del fm, state
        torch.cuda.empty_cache()
    base = rows["BPR (V10)"]
    log("== BPR 대비 (B 유저)")
    for name, r in rows.items():
        if name != "BPR (V10)":
            log(f"  {name}: Recall@20 {r[2] / base[2] - 1:+.1%}, @50 {r[3] / base[3] - 1:+.1%}, @100 {r[4] / base[4] - 1:+.1%}, "
                f"비인기 @100 {r[5] / base[5] - 1:+.1%}, 후보 밖 새 정답 @100 {r[7] - base[7]:+d}")
    log(f"끝 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
