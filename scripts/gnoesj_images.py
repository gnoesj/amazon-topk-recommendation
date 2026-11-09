"""상품 이미지 다운로드 + CLIP 이미지 임베딩 — 담당: gnoesj (최재성)

대회 규칙: 제공된 메타데이터(item_meta.jsonl의 images URL)에서 공개 사전학습 모델로 feature를 뽑는 것은 허용.

    python scripts/gnoesj_images.py download     # outputs/images/{item_id}.jpg (이미 받은 건 건너뜀)
    python scripts/gnoesj_images.py embed        # outputs/gnoesj_item_clip.npy (19547 x 512, 정규화)
"""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, OUTPUT_DIR  # noqa: E402
from src.data import load_item_meta  # noqa: E402

IMG_DIR = OUTPUT_DIR / "images"
CLIP_PATH = OUTPUT_DIR / "gnoesj_item_clip.npy"


def main_image_url(images):
    if not isinstance(images, list) or not images:
        return None
    main = [im for im in images if im.get("variant") == "MAIN"] or images
    return main[0].get("large") or main[0].get("thumb")


def _fetch(args):
    item_id, url = args
    path = IMG_DIR / f"{item_id}.jpg"
    if path.exists() or not url:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            path.write_bytes(data)
            return True
        except Exception:
            time.sleep(1 + attempt)
    return False


def download(workers: int = 8):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_item_meta(["images"])
    jobs = [(int(i), main_image_url(im)) for i, im in zip(meta["item_id"], meta["images"])]
    t, ok, fail = time.time(), 0, []
    with ThreadPoolExecutor(workers) as ex:
        for n, ((item_id, _), res) in enumerate(zip(jobs, ex.map(_fetch, jobs)), 1):
            ok += res
            if not res:
                fail.append(item_id)
            if n % 2000 == 0:
                print(f"{n:,}/{len(jobs):,}  ({time.time() - t:.0f}s)", flush=True)
    print(f"완료: 성공 {ok:,} / 실패 {len(fail)} (URL 없음 {sum(u is None for _, u in jobs)})  {time.time() - t:.0f}s")
    if fail:
        print("실패 예:", fail[:20])


def embed(model_name: str = "clip-ViT-B-32", batch: int = 64):
    """sentence-transformers의 CLIP 모델로 이미지 임베딩. 이미지가 없거나 깨진 아이템은 0 벡터."""
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    E = np.zeros((N_ITEMS, model.get_sentence_embedding_dimension()), np.float32)
    t = time.time()
    for s in range(0, N_ITEMS, batch):
        ids, imgs = [], []
        for i in range(s, min(s + batch, N_ITEMS)):
            p = IMG_DIR / f"{i}.jpg"
            try:
                imgs.append(Image.open(p).convert("RGB"))
                ids.append(i)
            except Exception:
                pass
        if imgs:
            E[ids] = model.encode(imgs, batch_size=batch, normalize_embeddings=True)
        if (s // batch) % 50 == 0:
            print(f"{s:,}/{N_ITEMS:,}  ({time.time() - t:.0f}s)", flush=True)
    np.save(CLIP_PATH, E)
    print(f"저장: {CLIP_PATH}  이미지 없는 아이템 {int((np.abs(E).sum(1) == 0).sum())}개  {time.time() - t:.0f}s")


if __name__ == "__main__":
    {"download": download, "embed": embed}[sys.argv[1]]()
