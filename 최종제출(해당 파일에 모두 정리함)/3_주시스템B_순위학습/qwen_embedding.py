"""[V12] 큰 범용 텍스트 임베딩 모델로 상품 표현 — Qwen3-Embedding (0.6B / 4B) — 담당: kwonyeonghun (권영훈)

근거: AlphaRec(Sheng et al., ICLR 2025) — LLM급 언어 모델의 상품 텍스트 표현에는 협업 신호가 들어 있고 모델이 클수록 좋아짐.
지금 파이프라인의 텍스트 표현은 bge-small(3,300만 파라미터). 같은 상품 텍스트(gpu.item_texts: 상품명 | 카테고리 | 브랜드 | 특징 5개)를
Qwen3-Embedding(Apache 2.0 공개 범용 모델, 로컬 GPU)으로 다시 임베딩해 모델 크기만 바꾼 효과를 본다.
문서 쪽 임베딩이라 지시문(prompt) 없이 인코딩, 마지막 토큰 pooling(모델 설정), L2 정규화.

    python "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습/qwen_embedding.py" 0.6B 4B
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features  # noqa: E402,F401  (src/ 경로 설정)
import gpu_ops as gpu  # noqa: E402
from base_features import log  # noqa: E402

from src.config import OUTPUT_DIR  # noqa: E402


def cache_path(size):
    return OUTPUT_DIR / f"kwonyeonghun_item_qwen3emb_{size}.npy"


def load_qwen_embeddings(size="4B", batch_size=16):
    path = cache_path(size)
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer

    t = time.time()
    model = SentenceTransformer(f"Qwen/Qwen3-Embedding-{size}", device="cuda",
                                model_kwargs={"dtype": torch.bfloat16}, tokenizer_kwargs={"padding_side": "left"})
    model.max_seq_length = 512
    texts = gpu.item_texts()
    order = np.argsort([len(x) for x in texts])  # 길이순으로 묶어 padding 낭비를 줄임
    E = model.encode([texts[j] for j in order], batch_size=batch_size, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
    out = np.empty_like(E, dtype=np.float32)
    out[order] = E
    np.save(path, out)
    log(f"Qwen3-Embedding-{size}: 상품 {len(out):,}개 × {out.shape[1]}차원 ({time.time() - t:.0f}s, "
        f"GPU 최대 {torch.cuda.max_memory_allocated() / 1e9:.1f}GB)")
    del model
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    for s in sys.argv[1:] or ["0.6B", "4B"]:
        load_qwen_embeddings(s)
