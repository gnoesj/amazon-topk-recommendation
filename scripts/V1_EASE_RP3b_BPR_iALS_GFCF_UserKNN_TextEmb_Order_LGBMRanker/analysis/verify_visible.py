"""점수 차이의 원인 분리: '보이는 이력 비율' vs '유저당 정답 개수'.  usage: python -I verify_visible.py <repo_copy>"""
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
REPO = _REPO
from src.data import load_train, to_csr  # noqa: E402
from src.metrics import gt_from_df, recall_at_k  # noqa: E402
from src.split import split_per_user  # noqa: E402
from src.topk import topk_batched  # noqa: E402
from sean237333_probe_split import itemknn, pop_all  # noqa: E402

train = load_train()
N = len(train)
rng = np.random.default_rng(0)


def run(name, tr, va):
    gt = gt_from_df(va)
    users = np.fromiter(gt.keys(), dtype=np.int32)
    seen = to_csr(tr)
    vis = 0.8 * len(tr) / N                          # 원본 대비 학습에 보이는 비율 (train = 원본의 80%)
    r = {m.__name__: recall_at_k(topk_batched(m(tr), users, seen), gt) for m in (pop_all, itemknn)}
    print(f"  {name:34s} 보이는비율 {vis*100:4.1f}% | 정답/유저 {len(va)/len(gt):.2f} | "
          f"pop {r['pop_all']:.5f}  itemknn {r['itemknn']:.5f}")
    return vis, r["itemknn"]


def drop_rows(df, frac):
    keep = rng.random(len(df)) >= frac
    return df[keep]


print("=== 같은 '보이는 비율 64%'에서 정답 개수만 바꾸기")
tr1, va1 = split_per_user(train, val_ratio=0.1)
tr2, va2 = split_per_user(train, val_ratio=0.2)
target = 0.8 * len(tr2) / N
run("(d) 검증 20%", tr2, va2)
run("(e) 검증 20%, 정답 절반만 채점", tr2, drop_rows(va2, 0.5))
run("(c) 검증 10% + train 일부 버림", drop_rows(tr1, 1 - len(tr2) / len(tr1)), va1)

print("\n=== 정답 구조 고정(검증 10%), 보이는 비율만 바꾸기 → 리더보드(80%)로 외삽")
pts = []
pts.append(run("(a) 검증 5%", *split_per_user(train, val_ratio=0.05)))
pts.append(run("(b) 검증 10%", tr1, va1))
for f in (0.111, 0.222):
    pts.append(run(f"(f) 검증 10% + train {f*100:.0f}% 버림", drop_rows(tr1, f), va1))
v, y = np.array(pts).T
a, b = np.polyfit(np.log(v), np.log(y), 1)
print(f"\n  ItemKNN ∝ (보이는비율)^{a:.2f} 로 적합 → 80%에서 예상 리더보드 ≈ {np.exp(b) * 0.8 ** a:.4f}")
