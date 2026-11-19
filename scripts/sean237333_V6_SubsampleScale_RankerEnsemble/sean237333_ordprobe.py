"""순서 정보(Dataset Ordering Artifact) 개선 가능성 진단 1·2단계 (최상윤) — 모델 학습 없음.

교수님 공지(이번 대회에 한해 순서 정보를 특징으로 활용 허용)에 따른 실험. 일반 추천 방법론 개선과 따로 기록한다.
평가 유저: B1 × fold 42·1·2. 이웃 정보는 각 fold의 관측 이력(tr)만 사용 (이웃의 숨김 10%도 가림). 정답은 평가에만 사용.
기존 후보: 유저당 약 647개 (sean237333_candB1_o{o}.npz, ord_30 출처 포함).

1) 거리·방향별 밀도: 블록 순서 offset d(−50..+50) 이웃이 산 상품(유저가 안 본 것) 중 정답 비율, 기존 후보 안/밖 구분.
2) 창(w=1·3·10·30)별 앞쪽만 / 뒤쪽만 / 양쪽 공통 상품의 정답 밀도 (후보 안/밖).
3) 후보 밖 잠재력: 기존 후보 밖에서 순서 점수 상위 N개(점수>0만)를 더했을 때 새 정답, 밀도, 후보 Recall.
   점수: w30 (기존 ord_w30 = Σ 1/|d|), both30 (양쪽 공통 우선), back30·fwd30 (한쪽만).
4) 이력 길이별·인기도별: 3)의 새 정답 (w30, N=30).

    python .../sean237333_ordprobe.py
"""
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
from gnoesj_features import load_block_rank, log  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR  # noqa: E402

DEV = CE.DEV
MAX_D = 50
WINDOWS = (1, 3, 10, 30)
NS = (10, 20, 30, 50, 100)


def nb_rows(fd, pos2user, pos, d):
    """B1 유저마다 offset d 이웃의 관측 상품 (B1 × 상품 bool). 범위 밖이면 빈 행."""
    q = pos + d
    ok = (q >= 0) & (q < len(pos2user))
    M = torch.zeros((len(pos), N_ITEMS), dtype=torch.bool, device=DEV)
    rows = np.flatnonzero(ok)
    sub = fd.X[pos2user[q[ok]]]
    r = np.repeat(rows, np.diff(sub.indptr))
    M[torch.from_numpy(r).to(DEV), torch.from_numpy(sub.indices.astype(np.int64)).to(DEV)] = True
    return M


def dens(mask, fd):
    """mask(B1 × 상품, 안 본 상품만) 안 정답 수·개수, 기존 후보 안/밖."""
    m = mask & ~fd.seen
    out = {}
    for nm, part in (("안", m & fd.C), ("밖", m & ~fd.C)):
        out[f"{nm}_n"] = int(part.sum())
        out[f"{nm}_hit"] = int((part & fd.G).sum())
    return out


def topn_new(score, fd, n):
    """기존 후보 밖·안 본 상품에서 점수>0 상위 n개 → (추가 수, 새 정답 수, 유저별 새 정답)."""
    s = score.masked_fill(fd.seen | fd.C | (score <= 0), -torch.inf)
    v, idx = torch.topk(s, n, dim=1)
    ok = torch.isfinite(v)
    hit = torch.gather(fd.G, 1, idx) & ok
    return int(ok.sum()), int(hit.sum()), hit, idx


def main() -> None:
    t0 = time.time()
    rank = load_block_rank()
    pos2user = np.argsort(rank)
    R1, R2, R3, R4, R5 = [], [], [], [], []
    for fd in CE.Folds():
        pos = rank[fd.users]
        base_in, base_gt = int((fd.G & fd.C).sum()), int(fd.G.sum())
        R3.append({"fold": fd.o, "score": "기존 후보", "N": 0, "추가": int(fd.C.sum()), "새 정답": base_in,
                   "base_gt": base_gt, "base_in": base_in})
        cnt_b = {w: torch.zeros((len(pos), N_ITEMS), device=DEV) for w in WINDOWS}
        cnt_f = {w: torch.zeros((len(pos), N_ITEMS), device=DEV) for w in WINDOWS}
        wb = torch.zeros((len(pos), N_ITEMS), device=DEV)
        wf = torch.zeros((len(pos), N_ITEMS), device=DEV)
        for d in range(1, MAX_D + 1):
            for sgn, cnt, wacc in ((-1, cnt_b, wb), (1, cnt_f, wf)):
                M = nb_rows(fd, pos2user, pos, sgn * d)
                R1.append({"fold": fd.o, "d": sgn * d, **dens(M, fd)})
                Mf = M.float()
                for w in WINDOWS:
                    if d <= w:
                        cnt[w] += Mf
                if d <= 30:
                    wacc += Mf / d
                del M, Mf
        for w in WINDOWS:
            b, f = cnt_b[w] > 0, cnt_f[w] > 0
            for nm, m in (("앞쪽만", b & ~f), ("뒤쪽만", f & ~b), ("양쪽", b & f)):
                R2.append({"fold": fd.o, "w": w, "구분": nm, **dens(m, fd)})
            # 양쪽 공통 중에서도 이웃 수별
            tot = cnt_b[w] + cnt_f[w]
            for k in (1, 2, 3, 5):
                m = (tot >= k) if k < 5 else (tot >= 5)
                R2.append({"fold": fd.o, "w": w, "구분": f"이웃 {k}명 이상", **dens(m, fd)})
        both = (wb > 0) & (wf > 0)
        scores = {"w30": wb + wf, "both30": (wb + wf) + 100.0 * both, "back30": wb, "fwd30": wf}
        for nm, S in scores.items():
            for n in NS:
                added, hit, H, idx = topn_new(S, fd, n)
                R3.append({"fold": fd.o, "score": nm, "N": n, "추가": added, "새 정답": hit,
                           "base_gt": base_gt, "base_in": base_in})
                if nm == "w30" and n == 30:
                    nh = H.sum(1).cpu().numpy()
                    for lab in CE.HIST_LABELS:
                        mm = fd.hbin == lab
                        R4.append({"fold": fd.o, "이력": lab, "정답": int(fd.n_gt.cpu().numpy()[mm].sum()),
                                   "기존 후보 안 정답": int((fd.G & fd.C).sum(1).cpu().numpy()[mm].sum()), "새 정답": int(nh[mm].sum())})
                    pb = fd.pbin[idx]
                    for j, lab in enumerate(CE.POP_LABELS):
                        R5.append({"fold": fd.o, "인기도": lab, "정답": int((fd.G & (fd.pbin == j)[None, :]).sum()),
                                   "기존 후보 안 정답": int((fd.G & fd.C & (fd.pbin == j)[None, :]).sum()),
                                   "새 정답": int((H & (pb == j)).sum())})
        log(f"  fold {fd.o} 완료 ({time.time() - t0:.0f}s)")
        del cnt_b, cnt_f, wb, wf, scores
        torch.cuda.empty_cache()

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)

    def finish(D, keys):
        D = D.groupby(keys, sort=False).sum(numeric_only=True).drop(columns="fold", errors="ignore").reset_index()
        for nm in ("안", "밖"):
            D[f"{nm}_밀도‰"] = D[f"{nm}_hit"] / D[f"{nm}_n"].clip(lower=1) * 1000
        D["밖_유저당"] = D["밖_n"] / (len(CE.FOLDS) * 9011)
        return D

    base_d = sum(r["base_in"] for r in R3 if r["N"] == 0) / sum(r["추가"] for r in R3 if r["N"] == 0) * 1000
    D1 = finish(pd.DataFrame(R1), ["d"]).sort_values("d")
    log(f"== 1) 거리·방향별 정답 밀도 (‰ = 1천 개당 정답, 기존 후보 전체 밀도 {base_d:.3f}‰)\n"
        + D1[["d", "안_n", "안_hit", "안_밀도‰", "밖_n", "밖_hit", "밖_밀도‰"]].round(3).to_string(index=False))
    D2 = finish(pd.DataFrame(R2), ["w", "구분"])
    log("== 2) 창별 앞쪽만/뒤쪽만/양쪽 공통\n"
        + D2[["w", "구분", "안_n", "안_hit", "안_밀도‰", "밖_n", "밖_hit", "밖_밀도‰", "밖_유저당"]].round(3).to_string(index=False))
    D3 = pd.DataFrame(R3).groupby(["score", "N"], sort=False).sum(numeric_only=True).drop(columns="fold").reset_index()
    gt, inn = D3.loc[D3["N"] == 0, "base_gt"].iloc[0], D3.loc[D3["N"] == 0, "base_in"].iloc[0]
    D3["밀도‰"] = D3["새 정답"] / D3["추가"].clip(lower=1) * 1000
    D3["유저당 추가"] = D3["추가"] / (len(CE.FOLDS) * 9011)
    D3["후보 Recall"] = np.where(D3["N"] == 0, inn / gt, (inn + D3["새 정답"]) / gt)
    log("== 3) 후보 밖 잠재력 (기존 후보 밖·점수>0 상위 N)\n"
        + D3[["score", "N", "유저당 추가", "새 정답", "밀도‰", "후보 Recall"]].round(4).to_string(index=False))
    D4 = pd.DataFrame(R4).groupby("이력", sort=False).sum(numeric_only=True).drop(columns="fold").reset_index()
    D4["후보 안 비율"] = D4["기존 후보 안 정답"] / D4["정답"]
    D4["새 정답/정답"] = D4["새 정답"] / D4["정답"]
    log("== 4a) 이력 길이별 (w30, N=30)\n" + D4.round(4).to_string(index=False))
    D5 = pd.DataFrame(R5).groupby("인기도", sort=False).sum(numeric_only=True).drop(columns="fold").reset_index()
    D5["후보 안 비율"] = D5["기존 후보 안 정답"] / D5["정답"]
    D5["새 정답/정답"] = D5["새 정답"] / D5["정답"]
    log("== 4b) 인기도별 (w30, N=30)\n" + D5.round(4).to_string(index=False))
    for nm, D in (("dist", D1), ("window", D2), ("topn", D3), ("hist", D4), ("pop", D5)):
        D.to_csv(OUTPUT_DIR / f"sean237333_ordprobe_{nm}.csv", index=False, encoding="utf-8-sig")
    log(f"완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
