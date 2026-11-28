#!/usr/bin/env bash
# V13 본 실행 (권영훈 PC): 확인 실험 fold 재사용 → 확인 실험 재현 → 묶음 단위 build_rest → local → final → mix
S="/c/Users/dksdi/AppData/Local/Temp/claude/6dd2af83362e96b7/fc5cdc9e-6f31-426d-86f9-cf5b2f9ddd97/scratchpad"
cd /c/Users/dksdi/dm_work/gnoesj || exit 9
export DATA_DIR="/c/Users/dksdi/OneDrive/바탕 화면/Kwon/학교관련/datamining_team/data/ssu-data-science-amazon-top-k-recommendation"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY=/c/Users/dksdi/dm_work/venv/Scripts/python.exe
L=outputs/V13/logs; mkdir -p $L
D=$L/driver.log
step() { echo "$(date +%H:%M:%S) ▶ $1" >> $D; }
fail() { echo "$(date +%H:%M:%S) ✖ $1 실패 (exit $2)" >> $D; exit $2; }
step import_gate; $PY -X utf8 -u "$S/v13_import_gate.py" outputs >> $L/import_gate.log 2>&1 || fail import_gate $?
step gate; $PY -X utf8 -u scripts/V13_FreedomRCandidates/v13_gate.py >> $L/gate.log 2>&1 || fail gate $?
$PY - >> $D 2>&1 <<'PYEOF' || fail gate_check $?
import json, sys
g = json.load(open("outputs/V13/gate.json"))
ok = abs(g["recall_v12"] - 0.08023) < 3e-4 and abs(g["recall_v13"] - 0.08132) < 3e-4 and g["go"]
print(f"gate 재현: v12 {g['recall_v12']:.5f} (확인 실험 0.08023), v13 {g['recall_v13']:.5f} (0.08132), go {g['go']} → {'OK' if ok else '불일치'}")
sys.exit(0 if ok else 7)
PYEOF
step build_rest; $PY -X utf8 -u scripts/V13_FreedomRCandidates/v13_build_chunked.py --stage rest --limit 90 >> $L/build_rest.log 2>&1 || fail build_rest $?
step "local→final→mix (run_v13.py --from local)"; $PY -X utf8 -u scripts/V13_FreedomRCandidates/run_v13.py --from local >> $D 2>&1 || fail run_v13 $?
echo "$(date +%H:%M:%S) 전체 끝" >> $D
