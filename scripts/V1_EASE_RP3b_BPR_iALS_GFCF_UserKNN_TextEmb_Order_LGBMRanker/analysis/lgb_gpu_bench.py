"""LightGBM CPU vs GPU: 실제 fold 데이터(600만 행)로 속도·AUC 비교."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
F = pd.read_pickle(sys.argv[1])
feats = [c for c in F.columns if c not in ("user_id", "item_id", "y", "src")]
us = F["user_id"].unique(); rng = np.random.default_rng(0); va_u = rng.choice(us, len(us) // 5, replace=False)
m = np.isin(F["user_id"].to_numpy(), va_u)
tr, va = F[~m], F[m]
print(f"학습 {len(tr):,}행 x {len(feats)}열, 검증 {len(va):,}행")
base = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=31, min_child_samples=300,
            feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, seed=42)
for name, extra in (("CPU 12스레드", dict(num_threads=12)),
                    ("GPU (255 bins)", dict(device_type="gpu", num_threads=12)),
                    ("GPU (63 bins)", dict(device_type="gpu", max_bin=63, num_threads=12))):
    try:
        t0 = time.time(); ds = lgb.Dataset(tr[feats], tr["y"]); ds.construct(); t1 = time.time()
        if "max_bin" in extra:
            ds = lgb.Dataset(tr[feats], tr["y"], params={"max_bin": 63}); ds.construct(); t1 = time.time()
        model = lgb.train({**base, **extra}, ds, num_boost_round=100)
        t2 = time.time()
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(va["y"], model.predict(va[feats]))
        print(f"{name:16s} 학습 100회 {t2 - t1:6.1f}s  (회당 {(t2 - t1) * 10:.0f}ms)  검증 AUC {auc:.5f}")
    except Exception as e:
        print(f"{name:16s} 실패: {str(e)[:200]}")
