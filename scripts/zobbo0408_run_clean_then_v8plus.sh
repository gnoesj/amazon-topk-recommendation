#!/usr/bin/env bash
set -euo pipefail

cd /home/chan/DataScience/DataMining_TeamProject
source /home/chan/.venvs/datamining-team/bin/activate
mkdir -p outputs/feature5_logs

echo "[pipeline] 1/2 clean_fullranker start"
OPENBLAS_NUM_THREADS=1 python -u scripts/zobbo0408_clean_fullranker.py \
  --ease-checkpoint outputs/1118_115629_zobbo0408_ease_validation.npz \
  --ease-mode candidate \
  --userknn-mode candidate \
  --userknn-neighbors 750 \
  --userknn-iuf-power 0.40 \
  --candidate-k 200 \
  --folds 3 \
  --seeds 42 43 44 \
  --no-submit \
  2>&1 | tee outputs/feature5_logs/45_clean_fullranker.log

# With pipefail, execution reaches here only after both Python and tee have
# exited successfully.  GPU/CPU memory owned by the first Python process has
# therefore been released before V8+ starts.
echo "[pipeline] 1/2 clean_fullranker complete"
echo "[pipeline] 2/2 v8_plus start"

OPENBLAS_NUM_THREADS=1 python -u scripts/zobbo0408_v8_plus.py \
  --mode local \
  --prepare-v8 \
  2>&1 | tee outputs/feature5_logs/46_v8_plus_local.log

echo "[pipeline] 2/2 v8_plus complete"
