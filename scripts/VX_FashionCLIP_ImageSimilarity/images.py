"""상품 이미지 다운로드와 이미지 임베딩 — 담당: kwonyeonghun (권영훈)

대회 설명이 활용 예로 든 "상품 이미지"(item_meta.jsonl의 images URL)를 내려받아, 공개 사전학습 모델로 임베딩합니다.
  - FashionCLIP (Chia 외, Scientific Reports 2022): Farfetch 패션 상품 약 70만 개로 학습. MIT 라이선스.
    학습 데이터가 Amazon과 무관하다고 명시돼 있어 대회 규칙("원본 Amazon 데이터 사용 금지")에 안전합니다.
  - 일반 CLIP (ViT-B/32): 비교용 (최재성 9단계에서 쓴 모델).

    python scripts/VX_FashionCLIP_ImageSimilarity/images.py download          # 대표(MAIN) 이미지 약 1만 9천 장 → outputs/images/
    python scripts/VX_FashionCLIP_ImageSimilarity/images.py embed             # FashionCLIP·CLIP 임베딩 → outputs/kwonyeonghun_img_*.npy
"""
import argparse
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)

from src.config import DATA_DIR, N_ITEMS, OUTPUT_DIR  # noqa: E402

IMG_DIR = OUTPUT_DIR / "images"
MODELS = {"fclip": "patrickjohncyh/fashion-clip", "clip": "openai/clip-vit-base-patch32"}


def main_image_urls() -> dict:
    """item_id → 대표 이미지 URL (MAIN의 large, 약 500px; 없으면 첫 이미지)."""
    out = {}
    for line in open(DATA_DIR / "item_meta.jsonl", encoding="utf-8"):
        r = json.loads(line)
        ims = [im for im in (r.get("images") or []) if im.get("large")]
        main = [im for im in ims if im.get("variant") == "MAIN"]
        if ims:
            out[int(r["item_id"])] = (main or ims)[0]["large"]
    return out


def _fetch(item_url, retries=3):
    item, url = item_url
    path = IMG_DIR / f"{item}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return item, True
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research; course project)"})
            with urllib.request.urlopen(req, timeout=20) as r:
                path.write_bytes(r.read())
            return item, True
        except Exception:
            time.sleep(1.5 * (k + 1))
    return item, False


def download(workers=12):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    urls = main_image_urls()
    t, ok, fail = time.time(), 0, []
    with ThreadPoolExecutor(workers) as ex:
        for n, (item, good) in enumerate(ex.map(_fetch, urls.items()), 1):
            ok += good
            if not good:
                fail.append(item)
            if n % 2000 == 0:
                print(f"  {n:,}/{len(urls):,}  ({time.time() - t:.0f}s)", flush=True)
    print(f"다운로드: 성공 {ok:,} / URL {len(urls):,} / 아이템 {N_ITEMS:,}, 실패 {len(fail)}개 ({time.time() - t:.0f}s)")
    (OUTPUT_DIR / "kwonyeonghun_img_failed.json").write_text(json.dumps(fail), encoding="utf-8")


def embed(name: str, batch=256) -> np.ndarray:
    """반환: (아이템 수 x 512) 정규화 임베딩. 이미지가 없는 아이템은 0 벡터. 결과는 outputs/에 캐시."""
    cache = OUTPUT_DIR / f"kwonyeonghun_img_{name}.npy"
    if cache.exists():
        return np.load(cache)
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODELS[name]).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODELS[name])
    E = None
    t = time.time()
    for s in range(0, N_ITEMS, batch):
        ids, ims = [], []
        for i in range(s, min(s + batch, N_ITEMS)):
            p = IMG_DIR / f"{i}.jpg"
            if not p.exists():
                continue
            try:
                ims.append(Image.open(io.BytesIO(p.read_bytes())).convert("RGB"))
                ids.append(i)
            except Exception:
                pass
        if not ims:
            continue
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            v = model.get_image_features(pixel_values=px)
            v = getattr(v, "pooler_output", v)  # transformers 버전에 따라 텐서 또는 출력 객체
            v = torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy()
        if E is None:
            E = np.zeros((N_ITEMS, v.shape[1]), np.float32)
        E[ids] = v
    print(f"임베딩 {name}: {MODELS[name]}, {int((np.abs(E).sum(1) > 0).sum()):,}개, {E.shape[1]}차원 ({time.time() - t:.0f}s, {dev})")
    np.save(cache, E)
    return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "embed"])
    ap.add_argument("--models", nargs="+", default=["fclip", "clip"])
    a = ap.parse_args()
    if a.step == "download":
        download()
    else:
        for m in a.models:
            embed(m)
