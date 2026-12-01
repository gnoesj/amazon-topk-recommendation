"""[V11] 리뷰 텍스트를 FREEDOM의 세 번째 모달리티로 — 상품-상품 고정 그래프 — 담당: kwonyeonghun (권영훈)

FREEDOM(Zhou & Shen, ACM MM 2023)은 모달리티마다 상품 kNN 그래프를 만들어 합친다. V10은 상품 설명 텍스트·속성 두 가지를 썼다.
여기서는 리뷰어들이 그 상품에 대해 쓴 글(제목 + 본문)을 세 번째 모달리티로 더한다:
  리뷰마다 bge-small 문장 임베딩(로컬 GPU, 공개 범용 모델) → 상품 = 그 fold의 보이는 이력에 있는 리뷰 임베딩 평균
  → cosine 이웃 10개 그래프. 숨긴 정답(va/test)의 리뷰는 상품 요약에 넣지 않는다 (fold마다 보이는 리뷰만).
리뷰에는 '누가·어떤 상황에서 샀는가'(선물, 사이즈, 용도)가 담겨 있어 상품 설명과 다른 정보일 수 있다.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

import gpu_ops as gpu
from freedom_model import DEV, P, _knn_graph

from src.config import N_ITEMS, OUTPUT_DIR
from src.data import load_reviews

CACHE = OUTPUT_DIR / "kwonyeonghun_review_bge.npz"


def review_embeddings():
    """(user_id, item_id, 임베딩 float16) — 리뷰 61만여 개, 최초 1회만 계산."""
    if CACHE.exists():
        z = np.load(CACHE)
        return z["u"], z["i"], z["E"]
    rv = load_reviews(["title", "text"])
    texts = (rv["title"].fillna("").astype(str) + ". " + rv["text"].fillna("").astype(str)).str.slice(0, 1500).tolist()
    E = gpu.encode_texts(texts, batch_size=512).astype(np.float16)
    u, i = rv["user_id"].to_numpy(np.int64), rv["item_id"].to_numpy(np.int64)
    np.savez(CACHE, u=u, i=i, E=E)
    return u, i, E


def item_review_matrix(df_visible, rev):
    """보이는 이력에 있는 리뷰만으로 상품별 평균 임베딩 (L2 정규화, 리뷰가 없으면 0)."""
    u, i, E = rev
    vis = np.isin(u * 100000 + i, df_visible["user_id"].to_numpy(np.int64) * 100000 + df_visible["item_id"].to_numpy())
    A = sp.csr_matrix((np.ones(vis.sum(), np.float32), (i[vis], np.arange(vis.sum()))), shape=(N_ITEMS, vis.sum()))
    Mi = A @ E[vis].astype(np.float32)
    Mi /= np.maximum(np.linalg.norm(Mi, axis=1, keepdims=True), 1e-9)
    return Mi


def review_graph(df_visible, rev, k=P["knn"]):
    Mi = torch.from_numpy(item_review_matrix(df_visible, rev)).to(DEV)
    G = _knn_graph(Mi @ Mi.T, k)
    del Mi
    torch.cuda.empty_cache()
    return G
