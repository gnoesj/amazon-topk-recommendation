"""V1 전체 실행: fold 생성 → 동작 점검 → 구성 비교 → 최종 학습 → 제출 파일. 중간에 사람 손이 필요 없습니다.

이미 만들어진 fold는 건너뛰므로, 중간에 멈췄다면 다시 실행하면 이어집니다.

    python scripts/V1_EASE_RP3b_BPR_iALS_GFCF_UserKNN_TextEmb_Order_LGBMRanker/run_all.py

환경변수
    DATA_DIR     대회 데이터 폴더 (src/config.py가 읽음)
    V1_COPY_TO   지정하면 제출 CSV와 실행 로그를 이 프로젝트 폴더의 submissions/, outputs/로 복사
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT, SUB = ROOT / "outputs", ROOT / "submissions"
LOG = OUT / "V1_run.log"
LR = "0.05"


def say(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} [run_all] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(script, *args):
    say(f"시작: {script} {' '.join(args)}")
    t = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, "-I", "-X", "utf8", "-u", str(HERE / script), *args],
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    say(f"종료: {script} (exit={code}, {(time.time() - t) / 60:.1f}분)")
    if code != 0:
        say("실패 → 중단. 위 로그의 오류를 확인하세요.")
        dest = os.environ.get("V1_COPY_TO")
        if dest:
            (Path(dest) / "outputs").mkdir(exist_ok=True)
            shutil.copy2(LOG, Path(dest) / "outputs" / LOG.name)
        sys.exit(code)


def main():
    OUT.mkdir(exist_ok=True)
    say("===== V1 전체 실행 시작 =====")
    if not (OUT / "kwonyeonghun_F6_s42.pkl").exists():
        run("features.py", "--seed", "42")
    if not (OUT / "kwonyeonghun_F6_test.pkl").exists():
        run("features.py", "--test")
    # 동작 점검: 적은 반복으로 학습~제출 파일 생성까지 한 번 통과시킨 뒤 점검용 파일은 지움
    run("ranker.py", "--configs", "v5eq", "--rounds", "15", "--n-models", "1", "--lr", LR)
    for f in list(SUB.glob("*_kwonyeonghun_ranker_v5eq_f1*.csv")) + [OUT / "kwonyeonghun_test_pred_v5eq.pkl"]:
        f.unlink(missing_ok=True)
    for seed in ("1", "2"):
        if not (OUT / f"kwonyeonghun_F6_s{seed}.pkl").exists():
            run("features.py", "--seed", seed, "--only-pos")
    run("ranker.py", "--diag")
    run("ranker.py", "--configs", "v5eq", "v6", "--extra-seeds", "1", "2", "--lr", LR)
    made = sorted(SUB.glob("*_kwonyeonghun_ranker_*.csv"))
    say("제출 파일: " + ", ".join(f.name for f in made))
    dest = os.environ.get("V1_COPY_TO")
    if dest:
        (Path(dest) / "submissions").mkdir(exist_ok=True)
        (Path(dest) / "outputs").mkdir(exist_ok=True)
        for f in made:
            shutil.copy2(f, Path(dest) / "submissions" / f.name)
        say(f"복사 완료 → {dest}")
    say("===== 완료 =====")
    if dest:
        shutil.copy2(LOG, Path(dest) / "outputs" / LOG.name)


if __name__ == "__main__":
    main()
