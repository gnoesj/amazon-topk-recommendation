"""k-core 보정이 실제로 남기는 몫(잔여 배율)과 기대 효과 추정.
1) 로컬(fold 42)에도 '적게 나온 상품일수록 va가 상대적으로 많은' 쏠림이 있는지 → 랭커가 이미 배운 몫
2) V8 로컬 예측이 c_tr 구간별로 보정(calibration)되어 있는지
3) 잔여 배율 = 테스트 쏠림 / 로컬 쏠림 → Q 캐시에 적용했을 때 top-20 변화량과
   '보정이 맞을 때 이득' / '보정이 틀렸을 때 손해' (같은 확률 척도에서 기대 적중 비율)
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\dksdi\dm_work\gnoesj")
from src.data import load_train
from src.split import split_per_user

O = r"C:\Users\dksdi\dm_work\gnoesj\outputs"
tr_full = load_train()
NI = int(tr_full["item_id"].max()) + 1
c = np.bincount(tr_full["item_id"], minlength=NI)
tr, va = split_per_user(tr_full, seed=42)
ctr = np.bincount(tr["item_id"], minlength=NI)
cva = np.bincount(va["item_id"], minlength=NI)
rate = len(va) / len(tr)

# 1) 로컬 쏠림: c_tr 구간별 va 평균 / (c_tr * rate)
print("[1] 로컬 쏠림 (fold 42): c_tr별 va 실제 / 단순 비례")
elev_loc = {}
for k in range(5, 61):
    m = ctr == k
    if m.sum() >= 20:
        elev_loc[k] = cva[m].mean() / (k * rate)
for k in (6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20, 30, 50):
    if k in elev_loc:
        print(f"  c_tr={k:3d}: 상품 {int((ctr == k).sum()):5d}, 배율 {elev_loc[k]:.2f}")

# 테스트 쏠림 (EM 결과)
cs, Et, nv = np.load(O + r"\kwonyeonghun_kcore_factor.npy")
elev_test = {int(a): b / d for a, b, d in zip(cs, Et, nv) if d > 0}

# Q 는 분위 매핑: 전체 train c 의 분위 → 로컬 c_tr 같은 분위
items = c > 0
qc = np.sort(c[items]); qt = np.sort(ctr[items])
def q_map(k):
    r = np.searchsorted(qc, k, side="left") + np.searchsorted(qc, k, side="right")
    return int(round(qt[min(int(r / 2), len(qt) - 1)]))

def smooth_loc(k):
    ks = [x for x in (k - 1, k, k + 1) if x in elev_loc]
    return np.mean([elev_loc[x] for x in ks]) if ks else 1.0

print("\n[3a] 잔여 배율 = 테스트 쏠림(c) / 로컬 쏠림(분위 대응 c_tr)")
resid = np.ones(NI)
for k in range(1, int(c.max()) + 1):
    if k in elev_test:
        resid[c == k] = elev_test[k] / smooth_loc(q_map(k))
# 큰 c 에서 1 이 되도록 정규화 (상품 간 상대값만 의미)
norm = np.median(resid[(c >= 40) & (c <= 200)])
resid /= norm
for k in (7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 30, 50):
    m = c == k
    if m.any():
        print(f"  c={k:3d} (로컬 대응 c_tr {q_map(k):3d}): 테스트 {elev_test.get(k, np.nan):.2f} / 로컬 {smooth_loc(q_map(k)):.2f}"
              f" → 잔여 {resid[m][0]:.2f}")

# 2) V8 로컬 예측 보정 상태 (B 유저 후보, c_tr 구간별 실제/예측)
u, i = np.load(O + r"\V6_local\ob_ui.npy")
p8 = dict(np.load(O + r"\V8_local\pred8.npz"))
pb = (0.8 * (0.7 * p8["xgb"] + 0.3 * p8["cat"]) + 0.2 * p8["mlp"]).astype(np.float64)
key = va["user_id"].to_numpy(np.int64) * 100000 + va["item_id"].to_numpy(np.int64)
y = np.isin(u.astype(np.int64) * 100000 + i.astype(np.int64), key)
print("\n[2] V8 로컬 예측 보정 (fold 42 B 후보): c_tr 구간별 실제 정답 / 예측 합")
bins = [(0, 9), (10, 11), (12, 13), (14, 16), (17, 25), (26, 50), (51, 10**9)]
k_r = ctr[i]
for a, b in bins:
    m = (k_r >= a) & (k_r <= b)
    print(f"  c_tr {a:3d}~{b if b < 10**8 else '':>3}: 후보 {m.sum():>9,}  실제 {y[m].sum():6,}  예측 {pb[m].sum():8.0f}  비 {y[m].sum() / pb[m].sum():.2f}")
del p8, pb, y, u, i

# 3b) Q 캐시에 잔여 배율 적용 → top-20 변화, 두 가설에서 기대 적중 변화
Q = pd.read_pickle(O + r"\kwonyeonghun_V8_Q_raw.pkl")
p = (0.8 * (0.7 * Q["xgb"] + 0.3 * Q["cat"]) + 0.2 * Q["mlp"]).to_numpy(np.float64)
idx = Q.index.to_numpy()
uu, ii = idx // 100000, (idx % 100000).astype(np.int64)
del Q
order = np.lexsort((-p, uu))
uu, ii, p = uu[order], ii[order], p[order]
start = np.r_[0, np.flatnonzero(np.diff(uu)) + 1]
n_users = len(start)


def top20_mask(score):
    o = np.lexsort((-score, uu))
    rank = np.empty(len(o), np.int64)
    pos = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    rank[o] = pos
    return rank < 20


base = top20_mask(p)
print(f"\n[3b] test 유저 {n_users:,}, 후보 {len(p):,}")
print(f"  현재 top-20 중 c<=13 상품 비율 {np.mean(c[ii[base]] <= 13):.3%}, 후보 중 {np.mean(c[ii] <= 13):.3%}")
for alpha in (1.0, 0.5):
    f = resid[ii] ** alpha
    new = top20_mask(p * f)
    changed = (new & ~base).sum() / n_users
    g_true = (p * f)[new].sum() / (p * f)[base].sum() - 1   # 보정이 맞을 때
    g_false = p[new].sum() / p[base].sum() - 1              # 보정이 틀렸을 때 (V8 확률이 맞을 때)
    print(f"  강도 {alpha:g}: 유저당 top-20 교체 {changed:.2f}개 | 보정이 맞으면 기대 적중 {g_true:+.2%}"
          f" (LB 환산 {0.08252 * g_true:+.5f}) | 틀리면 {g_false:+.2%} (LB 환산 {0.08252 * g_false:+.5f})")
