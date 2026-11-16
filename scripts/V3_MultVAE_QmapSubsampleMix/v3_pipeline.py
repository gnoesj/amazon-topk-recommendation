"""V3 전체 실행: fold 생성(o42, o1, o2, test) → 로컬 비교 → 제출 파일. 이미 만든 fold는 건너뜀."""
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
py = sys.executable
log = root / "outputs" / "V3_pipeline.log"
V3 = root / "scripts" / "V3"
steps = [[str(V3 / "features.py"), "--outer", o] for o in ("42", "1", "2")] + [[str(V3 / "features.py"), "--test"]]
steps += [[str(Path(sys.argv[2]) / "v3_check.py"), str(root)]]
steps += [[str(V3 / "ranker.py"), "final", "--feats", "raw", "--rounds", "1800", "--n-models", "3"]]
for st in steps:
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} [pipe] start {' '.join(Path(st[0]).name if i == 0 else x for i, x in enumerate(st))}\n")
        f.flush()
        code = subprocess.call([py, "-I", "-X", "utf8", "-u", *st], cwd=root, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"{time.strftime('%H:%M:%S')} [pipe] end exit={code}\n")
    if code != 0:
        break
