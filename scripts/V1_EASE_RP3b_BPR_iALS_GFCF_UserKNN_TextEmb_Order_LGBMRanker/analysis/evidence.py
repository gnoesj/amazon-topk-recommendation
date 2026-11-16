"""EASE 선택 근거: 숨긴 정답이 유저의 기존 아이템과 '함께 구매' 관계로 얼마나 연결되는가."""
import sys
import numpy as np, scipy.sparse as sp
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import N_ITEMS
from src.data import load_train, to_csr
from src.split import split_per_user

train = load_train(); tr, va = split_per_user(train)
X = to_csr(tr); C = (X.T @ X).tocsr(); C.setdiag(0); C.eliminate_zeros()
print(f"아이템 쌍 중 함께 구매된 적 있는 쌍: {C.nnz/2:,.0f}개 = 전체 쌍의 {C.nnz/(N_ITEMS*(N_ITEMS-1))*100:.2f}%")
v = C.data
print(f"함께 구매된 쌍의 공동 구매자 수: 1명 {np.mean(v==1)*100:.1f}%, 2명 {np.mean(v==2)*100:.1f}%, 3명 이상 {np.mean(v>=3)*100:.1f}%")

def link_stats(us, its, name):
    n_link, tot = [], []
    for s in range(0, len(us), 4000):
        u, i = us[s:s+4000], its[s:s+4000]
        M = X[u].multiply(C[i])                 # 유저의 train 아이템 중 정답과 함께 구매된 것
        n_link.append(np.asarray((M > 0).sum(1)).ravel()); tot.append(np.asarray(M.sum(1)).ravel())
    n_link, tot = np.concatenate(n_link), np.concatenate(tot)
    print(f"[{name}] 연결된 비율 {np.mean(n_link>0)*100:.1f}% | 2개 이상 아이템과 연결 {np.mean(n_link>=2)*100:.1f}% | "
          f"연결 아이템 수 평균 {n_link.mean():.2f} | 연결 강도 합 평균 {tot.mean():.2f}")
    return n_link

u, i = va.user_id.to_numpy(), va.item_id.to_numpy()
link_stats(u, i, "실제 정답 아이템  ")
rng = np.random.default_rng(0)
link_stats(u, rng.integers(0, N_ITEMS, len(u)), "무작위 아이템    ")
pop = np.bincount(tr.item_id, minlength=N_ITEMS).astype(float)
link_stats(u, rng.choice(N_ITEMS, len(u), p=pop/pop.sum()), "인기 비례 무작위 ")
du = np.asarray(X.sum(1)).ravel()
print(f"유저당 train 아이템 수: 중앙값 {np.median(du):.0f}, 최소 {du.min():.0f}")
