"""[주 시스템 B = A(V13) 코드 + [V14] 변경, 1단계] 데이터로 임베딩 캐시 만들기 (이미 있으면 건너뜀) — 담당: kwonyeonghun (권영훈)

  상품 메타 배열 (outputs/gnoesj_meta_arrays.pkl)              — 수 초
  상품 텍스트 bge-small 임베딩 (outputs/gnoesj_item_st_bge-small-en-v1.5.npy) — 1분 안쪽
  리뷰 61만 개 bge-small 임베딩 (outputs/kwonyeonghun_review_bge.npz)       — 약 6분 (FREEDOM-R 리뷰 그래프용)
  상품 텍스트 Qwen3-Embedding-4B 임베딩 (outputs/kwonyeonghun_item_qwen3emb_4B.npy) — 모델 약 8GB 내려받기 + 약 12분
모두 대회 제공 데이터(상품 메타, 리뷰 텍스트)만 입력으로 쓰는 공개 범용 모델이다 (대회 규칙 4번).
fold별 FREEDOM·FREEDOM-R 임베딩은 step2_build_folds.py가 fold를 만들 때 필요한 것만 학습한다.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as C  # noqa: E402
import gpu_ops as gpu  # noqa: E402
from base_features import load_meta_arrays, log  # noqa: E402
from review_graph import review_embeddings  # noqa: E402


def main():
    C.mkdirs()
    t = time.time()
    load_meta_arrays()
    log(f"상품 메타 배열 준비 ({time.time() - t:.0f}s)")
    t = time.time()
    gpu.load_st_embeddings()
    log(f"상품 텍스트 bge-small 임베딩 준비 ({time.time() - t:.0f}s)")
    t = time.time()
    review_embeddings()
    log(f"리뷰 bge-small 임베딩 준비 ({time.time() - t:.0f}s)")
    if C.L3_EMB == "qwen4b":
        from qwen_embedding import load_qwen_embeddings

        t = time.time()
        load_qwen_embeddings("4B")
        log(f"상품 텍스트 Qwen3-Embedding-4B 임베딩 준비 ({time.time() - t:.0f}s)")
    log("끝")


if __name__ == "__main__":
    main()
