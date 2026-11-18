"""후보 상한 올리기 측정 — 강한 협업 출처의 더 깊은 순위가 기존 후보에 없던 정답을 얼마나 효율적으로 끌어오는가.

대상: fold 42 B 유저(18,022명), 기존 후보 = V3~V8 후보(outputs/V6_local/ob_ui.npy, 유저당 약 647개)
후보 생성기는 fold 42와 같은 조건(분할 시드 42의 보이는 이력 tr)으로 다시 만들어 출처별 점수를 꺼냄 (FeatureBuilderV3._scores)
  (1) 출처 x 순위 구간(이미 본 상품 제외): 기존 후보 밖 상품 수, 그중 정답 수, 정밀도
  (2) 근거가 겹치는 후보: 기존 후보 밖 상품 중, 강한 출처 6개(EASE·RP3β·GF-CF·iALS·BPR·Mult-VAE) 가운데 몇 개가 상위 300위 안에 두었는가별 정밀도
기준: 기존 후보 정밀도 0.0715%, 실패한 비인기 텍스트 후보 0.075% (순효과 0), 시간 창 공동구매 0.017~0.022%

    python scripts/VX_AgreementCandidates/analysis/deepcand_probe.py
"""
import sys
import time

import numpy as np
import torch

# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from features import FeatureBuilderV3, load_M  # noqa: E402

from src.config import N_ITEMS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

SOURCES = ["s_ease", "s_rp3", "s_gfcf", "s_ials", "s_bpr", "s_vae", "s_uknn", "s_knn", "s_ease1k", "s_p3"]
STRONG = ["s_ease", "s_rp3", "s_gfcf", "s_ials", "s_bpr", "s_vae"]
SLICES = [(0, 100), (100, 200), (200, 300), (300, 500), (500, 1000)]
dev = "cuda"
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:5.0f}s] {m}")


train = load_train()
tr, va = split_per_user(train, seed=SEED)
users = np.array(sorted(va["user_id"].unique()))
A = np.random.default_rng(0).choice(users, len(users) // 2, replace=False)
usB = np.array(sorted(set(users.tolist()) - set(A.tolist())))
nU = len(usB)
row = np.full(users.max() + 1, -1)
row[usB] = np.arange(nU)
cu, ci = np.load(OUTPUT_DIR / "V6_local" / "ob_ui.npy")
cand = torch.zeros((nU, N_ITEMS), dtype=torch.bool, device=dev)
cand[torch.as_tensor(row[cu], device=dev), torch.as_tensor(ci, device=dev)] = True
vaB = va[np.isin(va["user_id"].to_numpy(), usB)]
gtm = torch.zeros((nU, N_ITEMS), dtype=torch.bool, device=dev)
gtm[torch.as_tensor(row[vaB["user_id"].to_numpy()], device=dev), torch.as_tensor(vaB["item_id"].to_numpy(), device=dev)] = True
n_gt = len(vaB)
n_gt_cand = (gtm & cand).sum().item()
log(f"B 유저 {nU:,}명, 정답 {n_gt:,}개 중 기존 후보 안 {n_gt_cand:,}개 (상한 {n_gt_cand / n_gt:.3f}), 후보 정밀도 {n_gt_cand / cand.sum().item():.4%}")

fb = FeatureBuilderV3(tr, load_M())
log("후보 생성기 준비 완료 (fold 42 조건)")

cnt = {(s, a, b): [0, 0] for s in SOURCES for a, b in SLICES}   # (기존 후보 밖 상품 수, 그중 정답 수)
agree = {k: [0, 0] for k in range(1, len(STRONG) + 1)}
for s in range(0, nU, 1024):
    ub = usB[s:s + 1024]
    rr = torch.arange(s, s + len(ub), device=dev)
    Xb = fb.X[ub]
    S = fb._scores(ub, Xb)
    seen = torch.zeros((len(ub), N_ITEMS), dtype=torch.bool, device=dev)
    r_, c_ = Xb.nonzero()
    seen[torch.as_tensor(r_, device=dev), torch.as_tensor(c_, device=dev)] = True
    out = ~cand[rr] & ~seen                      # 기존 후보 밖, 이미 본 상품 아님
    g = gtm[rr]
    votes = torch.zeros((len(ub), N_ITEMS), dtype=torch.int8, device=dev)
    for k in SOURCES:
        X = torch.as_tensor(np.ascontiguousarray(S[k], dtype=np.float32), device=dev).masked_fill(seen, float("-inf"))
        top = X.topk(1000, dim=1).indices
        for a, b in SLICES:
            idx = top[:, a:b]
            o = out.gather(1, idx)
            cnt[(k, a, b)][0] += o.sum().item()
            cnt[(k, a, b)][1] += (o & g.gather(1, idx)).sum().item()
        if k in STRONG:
            m = torch.zeros_like(seen)
            m.scatter_(1, top[:, :300], True)
            votes += m.to(torch.int8)
        del X, top
    for v in agree:
        m = out & (votes >= v)
        agree[v][0] += m.sum().item()
        agree[v][1] += (m & g).sum().item()
    del S, seen, out, votes
    torch.cuda.empty_cache()
log("출처별 점수 집계 완료")

base = n_gt_cand / cand.sum().item()
print(f"\n== (1) 출처 x 순위 구간: 기존 후보 밖 상품 (기존 후보 정밀도 {base:.4%})")
print(f"  {'출처':9s} {'순위':>9s} {'밖 상품/유저':>12s} {'새 정답':>7s} {'정밀도':>9s} {'기존 대비':>8s}")
for k in SOURCES:
    for a, b in SLICES:
        n, h = cnt[(k, a, b)]
        print(f"  {k:9s} {a + 1:4d}~{b:<4d} {n / nU:12.1f} {h:7,d} {h / max(n, 1):9.4%} {h / max(n, 1) / base:8.2f}x")
print(f"\n== (2) 근거가 겹치는 후보: 기존 후보 밖 상품 중 강한 출처 {len(STRONG)}개 가운데 v개 이상이 상위 300위 안에 둔 것")
print(f"  {'v':>3s} {'상품/유저':>10s} {'새 정답':>7s} {'정밀도':>9s} {'기존 대비':>8s} {'상한 +':>8s}")
for v, (n, h) in agree.items():
    print(f"  {v:3d} {n / nU:10.1f} {h:7,d} {h / max(n, 1):9.4%} {h / max(n, 1) / base:8.2f}x {h / n_gt:+8.4f}")
log("끝")
