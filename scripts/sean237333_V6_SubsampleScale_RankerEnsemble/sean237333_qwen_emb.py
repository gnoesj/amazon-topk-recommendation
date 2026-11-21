"""Qwen3-Embedding-4B 상품 텍스트 임베딩 (최상윤) — 권영훈 V12 qwen_emb.py와 같은 방식 (아이디어·설정 출처: 권영훈).

공개 범용 사전학습 모델(Apache 2.0)로 제공된 상품 메타데이터(상품명 | 카테고리 | 브랜드 | 특징 5개, gpu.item_texts)만 인코딩.
대회 규칙 4번(공개 사전학습 모델로 메타데이터 특징 추출 허용) 범위. Amazon 리뷰로 학습된 인코더(BLaIR 등)는 쓰지 않음.
문서 쪽이라 지시문 없이, 마지막 토큰 pooling(모델 설정), L2 정규화. 출력: outputs/sean237333_item_qwen3emb_4B.npy

    python .../sean237333_qwen_emb.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "gnoesj_base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu  # noqa: E402
from gnoesj_features import log  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402

PATH = OUTPUT_DIR / "sean237333_item_qwen3emb_4B.npy"


def load(batch_size: int = 16) -> np.ndarray:
    if PATH.exists():
        return np.load(PATH)
    from sentence_transformers import SentenceTransformer

    t = time.time()
    model = SentenceTransformer("Qwen/Qwen3-Embedding-4B", device="cuda",
                                model_kwargs={"dtype": torch.bfloat16}, tokenizer_kwargs={"padding_side": "left"})
    model.max_seq_length = 512
    texts = gpu.item_texts()
    order = np.argsort([len(x) for x in texts])
    E = model.encode([texts[j] for j in order], batch_size=batch_size, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
    out = np.empty_like(E, dtype=np.float32)
    out[order] = E
    np.save(PATH, out)
    log(f"Qwen3-Embedding-4B: 상품 {len(out):,}개 × {out.shape[1]}차원 ({time.time() - t:.0f}s, GPU 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB)")
    return out


if __name__ == "__main__":
    load()
