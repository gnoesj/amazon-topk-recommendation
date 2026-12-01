"""[주 시스템 B = A(V13) 코드 + [V14] 변경, 2단계, RAM 절약판] fold 파일을 유저 묶음(1,024명) 단위로 만들기 — 담당: kwonyeonghun (권영훈)

step2_build_folds.py와 같은 파일을 같은 내용으로 만든다. 다른 점은 RAM뿐이다:
  step2_build_folds.py는 fold 하나(유저 36,043명, 약 2,500만 행)를 한 번에 만들어 RAM 32GB PC에서 최고 약 90%까지 쓴다.
  여기서는 1,024명씩 만들어 묶음마다 디스크에 쓰고, fold가 끝나면 합친다 (2026-11-27 확인 실험에서 최고 77.8%).
  유저별로만 계산하는 특징(순위·정규화, 오답 해시 표본, 정답 있는 유저만)이라 묶음으로 나눠도 결과가 같다.
FREEDOM 임베딩(fr_*)이 V13 emb 폴더에 있으면 그대로 쓴다 (권영훈 PC: V12가 쓴 V10 임베딩을 복사해 둠).
끊기면 같은 명령으로 다시 실행 → 끝난 묶음·fold는 건너뛴다. 스스로 RAM이 --limit %를 넘으면 멈춘다.

    python "최종제출(해당 파일에 모두 정리함)/3_주시스템B_순위학습/step2_build_folds_low_ram.py" --stage rest [--chunk 1024] [--limit 90]
"""
import argparse
import ctypes
import gc
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as C  # noqa: E402
import features as FT  # noqa: E402
import ranker as R  # noqa: E402
import candidate_sources as V  # noqa: E402
from base_features import log  # noqa: E402
from l3ae_model import L3AE, semantic_matrix  # noqa: E402
from step2_build_folds import jobs, l3_embeddings, outputs  # noqa: E402

from src.data import load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402


class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def ram_pct():
    if os.name != "nt":
        return 0.0
    m = MEMSTAT()
    m.dwLength = ctypes.sizeof(MEMSTAT)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return 100.0 * (1 - m.ullAvailPhys / m.ullTotalPhys)


PEAK = [0.0]


def watchdog(limit):
    while True:
        p = ram_pct()
        PEAK[0] = max(PEAK[0], p)
        if p >= limit:
            print(f"RAM {p:.1f}% >= {limit}% → 멈춤 (같은 명령으로 다시 실행하면 이어서 함)", flush=True)
            os._exit(3)
        time.sleep(1)


def chunk_dir(name):
    return C.FOLDS / "chunks" / name


def concat_lowmem(paths):
    """묶음 파일을 미리 잡아 둔 배열에 차례로 채워 합침 (pd.concat의 2배 메모리를 피함)."""
    n, cols, a = [], None, 0
    for q in paths:
        F = pd.read_pickle(q)
        n.append(len(F))
        if cols is None:
            dtypes = F.dtypes
        del F
    cols = {c: np.empty(sum(n), dtypes[c]) for c in dtypes.index}
    for q, m in zip(paths, n):
        F = pd.read_pickle(q)
        for c in cols:
            cols[c][a:a + m] = F[c].to_numpy()
        a += m
        del F
    return pd.DataFrame(cols, copy=False)


def save_merged(parts, out):
    tmp = out.with_suffix(".tmp")
    pd.to_pickle(concat_lowmem(parts), tmp)
    tmp.replace(out)
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gate", "rest"), required=True)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--limit", type=float, default=90.0)
    a = ap.parse_args()
    threading.Thread(target=watchdog, args=(a.limit,), daemon=True).start()
    C.mkdirs()
    t0 = time.time()
    train = load_train()
    tu, A, B = C.users_AB()
    isA = np.zeros(tu.max() + 1, bool)
    isA[A] = True
    users = np.sort(np.concatenate([A, B]))
    chunks = np.array_split(users, math.ceil(len(users) / a.chunk))
    M = S_q = None
    js = jobs(a.stage)
    for n_job, (kind, o) in enumerate(js):
        name, outs = outputs(kind, o)
        if all(q.exists() for q in outs):
            log(f"{name}: 이미 있음")
            continue
        cd = chunk_dir(name)
        cd.mkdir(parents=True, exist_ok=True)
        heads = ([(h, arm) for h in "AB" for arm in C.ARMS] if kind == "train" else [(h, None) for h in "AB"])

        def part(h, arm, k):
            return cd / (f"{h}sub_{arm}_c{k:02d}.pkl" if arm else f"{h}_c{k:02d}.pkl")

        def evpart(arm, k):
            return cd / f"Beval_{arm}_c{k:02d}.pkl"

        todo = [k for k in range(len(chunks)) if not (cd / f"c{k:02d}.done").exists()]
        t = time.time()
        if todo:
            if M is None:
                M = FT.load_M()
                S_q = semantic_matrix(C.LF_L3, E=l3_embeddings())
            hist, va = (train, None) if kind == "test" else split_per_user(train, seed=o)
            p_fr, p_frr = V.ensure_freedom(name, hist)
            p_s = V.ensure_frr_seeds(name, hist)  # [V14]
            l3 = L3AE(hist, S=S_q)
            fU, fI = V.load_emb(p_frr)
            b = V.BuilderV13(hist, M, l3.B, fU, fI, vae_epochs=C.VAE_EPOCHS)
            b.fra = V.FraScore([p_frr, *p_s], b.X)  # [V14]
            fn_frr, fn_fr = V.emb_fn(p_frr, b.X), V.emb_fn(p_fr, b.X)
            log(f"{name}: 준비 완료 ({time.time() - t:.0f}s), 남은 묶음 {len(todo)}/{len(chunks)}, RAM {ram_pct():.1f}% (최고 {PEAK[0]:.1f}%)")
            rows = frr_n = gt_n = frr_gt = 0
            for k in todo:
                F = b.build(chunks[k])
                if va is not None:
                    F = FT.label(F, va)
                u, i = F["user_id"].to_numpy(), F["item_id"].to_numpy()
                F["l3q_rank"] = V.score_rank(l3.scores, u, i)[1]
                F["frr_rank"] = V.score_rank(fn_frr, u, i)[1]
                F["fra_rank"] = V.score_rank(b.fra, u, i)[1]  # [V14]
                F["fr_s"], F["fr_rank"] = V.score_rank(fn_fr, u, i)
                torch.cuda.empty_cache()
                src = F["src"].to_numpy().astype(np.uint32)
                frr_only = ~V.arm_mask(src, "v12")
                rows, frr_n = rows + len(F), frr_n + int(frr_only.sum())
                if va is not None:
                    y = F["y"].to_numpy() == 1
                    gt_n, frr_gt = gt_n + int(y.sum()), frr_gt + int((frr_only & y).sum())
                a_mask = isA[u]
                for h, arm in heads:
                    hm = a_mask if h == "A" else ~a_mask
                    if kind == "train":
                        H = F[hm & V.arm_mask(src, arm)].reset_index(drop=True)
                        H = FT.add_rank_features(H, R.RANKED)
                        if o == C.EVAL_FOLD and h == "B":
                            pd.to_pickle(H, evpart(arm, k))
                        pd.to_pickle(V.sampled(H, o), part(h, arm, k))
                        del H
                    else:
                        pd.to_pickle(F[hm].reset_index(drop=True), part(h, None, k))
                    gc.collect()
                (cd / f"c{k:02d}.done").touch()
                del F, src, frr_only
                gc.collect()
            nu = sum(len(chunks[k]) for k in todo)
            log(f"{name}: 묶음 {len(todo)}개 끝 — 유저당 {rows / nu:.0f}개 (FREEDOM-R 3회 평균 출처로만 {frr_n / nu:.1f}개"
                + (f"; 정답: 후보 안 {gt_n:,}, FREEDOM-R 3회 평균 출처로만 {frr_gt:,}" if va is not None else "")
                + f") — {time.time() - t:.0f}s, RAM 최고 {PEAK[0]:.1f}%")
            del b, l3, fU, fI, fn_frr, fn_fr, hist, va
            gc.collect()
            torch.cuda.empty_cache()
        for h, arm in heads:
            out = C.sub_path(o, h, arm) if kind == "train" else C.half_path(name, h)
            if not out.exists():
                save_merged([part(h, arm, k) for k in range(len(chunks))], out)
        if kind == "train" and o == C.EVAL_FOLD:
            for arm in C.ARMS:
                if not C.eval_path(arm).exists():
                    save_merged([evpart(arm, k) for k in range(len(chunks))], C.eval_path(arm))
        assert all(q.exists() for q in outs), [q.name for q in outs if not q.exists()]
        shutil.rmtree(cd)
        done = n_job + 1
        log(f"{name}: 저장 ({time.time() - t:.0f}s) | {done}/{len(js)}, 누적 {(time.time() - t0) / 60:.0f}분, "
            f"RAM 최고 {PEAK[0]:.1f}%, 여유 디스크 {shutil.disk_usage(C.OUT).free / 1e9:.0f}GB")
    log(f"끝 ({(time.time() - t0) / 60:.0f}분)")


if __name__ == "__main__":
    main()
