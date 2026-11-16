import sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR  # noqa: E402
D = str(DATA_DIR)
rv=pd.read_json(D+"/train_reviews.jsonl",lines=True)[["user_id","item_id"]]
tr=pd.read_csv(D+"/train.csv")
u=rv.user_id.values; i=rv.item_id.values; N=len(rv)
print("앞 30행 (user,item):", list(zip(u[:30].tolist(), i[:30].tolist())))
print("연속 행 같은 유저 비율 %.4f | 같은 아이템 비율 %.4f"%((u[1:]==u[:-1]).mean(), (i[1:]==i[:-1]).mean()))
rng=np.random.default_rng(0); p=rng.permutation(N)
print("셔플 시 같은 아이템 비율 %.5f"%((i[p][1:]==i[p][:-1]).mean()))
# 유저 블록 여부
runs_u=1+(u[1:]!=u[:-1]).sum(); runs_i=1+(i[1:]!=i[:-1]).sum()
print("유저 run 수",runs_u,"(유저 수 36043) | 아이템 run 수",runs_i,"(아이템 수 19547)")
# train.csv 순서도 확인
tu=tr.user_id.values; ti=tr.item_id.values
print("train.csv: 연속 같은 유저 %.4f, 같은 아이템 %.4f, user_id 단조증가 %s"%((tu[1:]==tu[:-1]).mean(),(ti[1:]==ti[:-1]).mean(), bool((np.diff(tu)>=0).all())))
# 유저의 파일 내 평균 위치 → 가까운 유저끼리 아이템 공유?
pos=pd.Series(np.arange(N)).groupby(u).agg(["min","mean","max"])
print("유저별 행 위치 범위(max-min) 중앙값:", (pos["max"]-pos["min"]).median(), "/ 전체", N)
order=pos["min"].sort_values().index.values   # 첫 등장 순서
sets=tr.groupby("user_id").item_id.apply(set)
def share(o,d):
    return np.mean([len(sets[a]&sets[b])>0 for a,b in zip(o[:-d],o[d:])])
ro=rng.permutation(order)
for d in (1,2,5,20,100,1000):
    print(f"  첫등장 순서 거리 {d:>4}: 아이템 공유 유저쌍 비율 {share(order,d):.4f} (랜덤 {share(ro,d):.4f})")
# user_id 번호 자체의 인접성
ids=np.arange(36043)
for d in (1,5,100):
    print(f"  user_id 번호 거리 {d:>3}: 공유 비율 {share(ids,d):.4f}")
