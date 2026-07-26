#!/usr/bin/env bash
# Queue the big-M small-K experiment to start only after the main grid finishes,
# to avoid CPU contention. Waits on the main-grid PID, then runs big-M + Sparse-DCM
# on the small-K subset with a 300s per-solve time limit.
set -euo pipefail

BASE="${BASE:-$HOME/Research/sparse_dcm_ijoc_experiments}"
PY="${PY:-$BASE/.venv/bin/python}"
MAIN_PID_FILE="${MAIN_PID_FILE:-/tmp/main_grid.pid}"
LOG_FILE="${LOG_FILE:-$BASE/logs/bigm_run.log}"

mkdir -p "$BASE/logs" "$BASE/outputs/synthetic"
cd "$BASE/code"

MAIN_PID="$(cat "$MAIN_PID_FILE")"
echo "[queue] waiting for main-grid PID ${MAIN_PID} at $(date)" >> "$LOG_FILE"
while kill -0 "${MAIN_PID}" 2>/dev/null; do
  sleep 60
done

echo "[queue] main grid finished; starting big-M at $(date)" >> "$LOG_FILE"
"$PY" -u D02_run_synthetic_grid.py \
  --manifest synthetic_data/bigm_subset_manifest.csv \
  --out "$BASE/outputs/synthetic/bigm_results.csv" \
  --methods BigM-MINLP Sparse-DCM \
  --big-m-max-k 100 --big-m-time-budget 300 \
  >> "$LOG_FILE" 2>&1
echo "[queue] big-M finished at $(date)" >> "$LOG_FILE"
