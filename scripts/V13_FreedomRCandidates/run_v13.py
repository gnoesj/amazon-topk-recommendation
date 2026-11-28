"""[V13] 전체 실행 진입점 — 이것 하나만 실행하면 된다 — 담당: kwonyeonghun (권영훈)

    python scripts/V13_FreedomRCandidates/run_v13.py --smoke        # 먼저: 작은 규모로 흐름 점검 (약 20분)
    python scripts/V13_FreedomRCandidates/run_v13.py                # 본 실행 (약 17~19시간)
    python scripts/V13_FreedomRCandidates/run_v13.py --v3 <v3 CSV>  # 끝에 팀 앙상블(V13 + v3)까지
    옵션: --force (확인 실험·로컬 판정이 실패해도 계속), --from <단계 이름> (그 단계부터)

단계 (각각 새 프로세스, 로그는 outputs/V13/logs/<단계>.log, 실패하면 그 자리에서 멈춤):
  check_env → prep_embeddings → build_gate → gate (판정) → build_rest → local (판정) → final → mix → [ens]
끝난 일은 각 단계가 알아서 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 이어서 한다.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [("check_env", "check_env.py", []), ("prep_embeddings", "prep_embeddings.py", []),
         ("build_gate", "v13_build.py", ["--stage", "gate"]), ("gate", "v13_gate.py", []),
         ("build_rest", "v13_build.py", ["--stage", "rest"]), ("local", "v13_local.py", []),
         ("final", "final13.py", []), ("mix", "mix13.py", [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--v3", default=None)
    ap.add_argument("--from", dest="start", default=None, choices=[s[0] for s in STEPS] + ["ens"])
    a = ap.parse_args()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.pop("V13_SMOKE", None)
    env.pop("V13_FORCE", None)
    if a.smoke:
        env["V13_SMOKE"] = "1"
        env["V13_FORCE"] = "1"  # 스모크는 판정과 관계없이 끝까지 흐름을 점검
    if a.force:
        env["V13_FORCE"] = "1"
    out = HERE.parents[1] / "outputs" / ("V13_smoke" if a.smoke else "V13")  # v13cfg.OUT과 같은 경로
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    steps = STEPS + ([("ens", "ens13.py", [a.v3])] if a.v3 else [])
    if a.start:
        steps = steps[[s[0] for s in steps].index(a.start):]
    t0 = time.time()
    print(f"V13 {'스모크 테스트' if a.smoke else '본 실행'} — 결과 폴더 {out}", flush=True)
    for name, script, args in steps:
        log = logs / f"{name}.log"
        t = time.time()
        print(f"{time.strftime('%H:%M:%S')} ▶ {name} 시작 (로그: {log})", flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {name} 시작\n")
            f.flush()
            rc = subprocess.call([sys.executable, "-X", "utf8", "-u", str(HERE / script), *args], stdout=f,
                                 stderr=subprocess.STDOUT, env=env)
        if rc != 0:
            print(f"{time.strftime('%H:%M:%S')} ✖ {name} 실패 (exit {rc}). 로그 끝부분을 확인하세요: {log}", flush=True)
            sys.exit(rc)
        print(f"{time.strftime('%H:%M:%S')} ✔ {name} 완료 ({(time.time() - t) / 60:.1f}분)", flush=True)
        if name == "gate":
            g = json.loads((out / "gate.json").read_text())
            print(f"   확인 실험: v12 {g['recall_v12']:.5f} → v13 {g['recall_v13']:.5f} ({g['rel_gain']:+.2%}), 기준 +0.6% → "
                  f"{'통과' if g['go'] else '미달'}", flush=True)
            if not g["go"] and not a.force and not a.smoke:
                print("   미리 정한 기준 미달 → 여기서 멈춥니다 (나머지 약 15시간 절약). 계속하려면 --force", flush=True)
                return
        if name == "local":
            d = json.loads((out / "decision.json").read_text())
            print(f"   로컬 교차: v12 {d['cv_v12']:.5f} → v13 {d['cv_v13']:.5f}, go={d['go']}, 신경망 비중 {d['w_mlp']}", flush=True)
            if not d["go"] and not a.force and not a.smoke:
                print("   v13이 v12보다 높지 않음 → 여기서 멈춥니다. 계속하려면 --force", flush=True)
                return
    print(f"{time.strftime('%H:%M:%S')} 전체 완료 ({(time.time() - t0) / 3600:.1f}시간)", flush=True)


if __name__ == "__main__":
    main()
