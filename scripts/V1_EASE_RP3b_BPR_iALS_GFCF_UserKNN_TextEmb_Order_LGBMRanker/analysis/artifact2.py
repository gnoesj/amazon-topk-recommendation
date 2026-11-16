import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.stdout.reconfigure(encoding="utf-8")
# ── 경로: 저장소 루트(src/), scripts/, 버전 폴더(코드·gnoesj_base)를 자동으로 찾음 ──
from pathlib import Path as _P  # noqa: E402
_VER = _P(__file__).resolve().parents[1]
_REPO = _P(__file__).resolve().parents[3] if _P(__file__).resolve().parent.name == "analysis" else _P(__file__).resolve().parents[2]
for _p in (_REPO, _REPO / "scripts", _VER / "gnoesj_base", _VER):
    sys.path.insert(0, str(_p))
from src.config import DATA_DIR, N_USERS, N_ITEMS
from src.data import load_train, to_csr
from src.metrics import gt_from_df, recall_at_k
from src.split import split_per_user
from src.topk import topk_batched
from sean237333_probe_split import itemknn
rv=pd.read_json(DATA_DIR/"train_reviews.jsonl",lines=True)[["user_id"]]
first=rv.reset_index().groupby("user_id")["index"].min().sort_values()
rank=np.empty(N_USERS,dtype=np.int64); rank[first.index.values]=np.arange(N_USERS)   # 유저 → 파일 내 순번
train=load_train(); tr,va=split_per_user(train); gt=gt_from_df(va)
users=np.fromiter(gt.keys(),dtype=np.int32); X=to_csr(tr)
def norm(S):
    m=S.max(axis=1,keepdims=True); m[m==0]=1; return S/m
def neigh(w):
    rows,cols,vals=[],[],[]
    by_rank=np.argsort(rank)
    for d in range(1,w+1):
        for a,b in ((by_rank[:-d],by_rank[d:]),(by_rank[d:],by_rank[:-d])):
            rows.append(a);cols.append(b);vals.append(np.full(len(a),1.0/d))
    W=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N_USERS,N_USERS))
    return lambda us:(W[us]@X).toarray()
knn=itemknn(tr)
print("itemknn 단독: %.5f"%recall_at_k(topk_batched(knn,users,X),gt))
for w in (1,2,5,10,20):
    f=neigh(w)
    r=recall_at_k(topk_batched(f,users,X),gt)
    print(f"이웃 유저(±{w}) 아이템만: {r:.5f}")
f=neigh(10)
for a in (0.3,1,3):
    r=recall_at_k(topk_batched(lambda us:norm(knn(us))+a*norm(f(us)),users,X),gt)
    print(f"itemknn + {a}×이웃(±10): {r:.5f}")
