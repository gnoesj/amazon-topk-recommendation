"""[V13 0단계] 실행 환경 점검 — 문제가 있으면 [실패]를 출력하고 종료 코드 1 — 담당: kwonyeonghun (권영훈)

확인: Python·패키지 버전, CUDA GPU와 메모리, RAM, 디스크 여유, 대회 데이터 파일 5개, 저장소 경로(OneDrive 동기화 폴더 경고).
"""
import importlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 저장소 루트 (src/)
SMOKE = os.environ.get("V13_SMOKE") == "1"

NEED = {"numpy": "2.", "pandas": "2.", "scipy": None, "sklearn": None, "torch": None, "xgboost": "3.", "lightgbm": None,
        "sentence_transformers": None, "transformers": None}
DATA_FILES = ["train.csv", "test.csv", "item_meta.jsonl", "train_reviews.jsonl", "sample_submission.csv"]


def ram_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong)] + [(f"x{k}", ctypes.c_ulonglong) for k in range(5)]
        m = MS()
        m.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.tot / 1e9
    except Exception:
        try:
            import os

            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        except Exception:
            return float("nan")


def main():
    bad, warn = [], []
    print(f"Python {sys.version.split()[0]}")
    for mod, prefix in NEED.items():
        try:
            v = importlib.import_module(mod).__version__
            ok = prefix is None or v.startswith(prefix)
            print(f"  {mod:22s} {v}" + ("" if ok else f"   ← {prefix}x 권장"))
            if not ok:
                warn.append(f"{mod} {v} (권장 {prefix}x)")
        except Exception as e:
            print(f"  {mod:22s} 없음 ({e.__class__.__name__})")
            bad.append(f"패키지 {mod} 없음")
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f}GB, torch CUDA {torch.version.cuda}")
            if p.total_memory / 1e9 < 15:
                warn.append(f"GPU 메모리 {p.total_memory / 1e9:.1f}GB (16GB 권장; 최대 사용 약 12GB)")
        else:
            bad.append("CUDA GPU를 torch가 찾지 못함 (CUDA 빌드 torch 설치 필요)")
    except Exception:
        pass
    r = ram_gb()
    print(f"RAM: {r:.1f}GB")
    if r < 31:
        (warn if SMOKE else bad).append(f"RAM {r:.1f}GB (본 실행은 32GB 이상 필요: 학습 행렬 단계 최대 약 22GB + 시스템)")
    from src.config import DATA_DIR, OUTPUT_DIR, ROOT

    free = shutil.disk_usage(ROOT).free / 1e9
    need = 10 if SMOKE else 150
    print(f"저장소: {ROOT}\n  outputs: {OUTPUT_DIR}, 디스크 여유 {free:.0f}GB")
    if free < need:
        bad.append(f"디스크 여유 {free:.0f}GB ({'스모크' if SMOKE else '본 실행'}에 약 {need}GB 필요)")
    if "onedrive" in str(ROOT).lower():
        warn.append("저장소가 OneDrive 폴더 안: outputs/에 약 130GB가 생겨 동기화가 걸릴 수 있음 → 동기화 밖으로 옮기는 것을 권장")
    print(f"데이터: {DATA_DIR}")
    for f in DATA_FILES:
        ok = (DATA_DIR / f).exists()
        print(f"  {f:24s} {'있음' if ok else '없음'}")
        if not ok:
            bad.append(f"데이터 파일 {f} 없음 ({DATA_DIR})")
    for w in warn:
        print(f"[주의] {w}")
    for b in bad:
        print(f"[실패] {b}")
    if bad:
        sys.exit(1)
    print("[통과] 실행 환경 점검 완료")


if __name__ == "__main__":
    main()
