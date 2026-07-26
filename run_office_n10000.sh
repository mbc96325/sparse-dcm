#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-$HOME/Research/sparse_dcm_ijoc_experiments}"
PY="${PY:-$BASE/.venv/bin/python}"
RUN_ID="${RUN_ID:?RUN_ID must match the active office run}"
RUN_ROOT="$BASE/outputs/$RUN_ID"
MANIFEST_DIR="$BASE/code/synthetic_data/office_manifests"
LOG_DIR="$BASE/logs/$RUN_ID"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$RUN_ROOT/synthetic" "$LOG_DIR"
cd "$BASE/code"

"$PY" D12_prepare_manifest_subset.py \
  --manifest synthetic_data/manifest.csv \
  --out-dir "$MANIFEST_DIR" \
  --prefix n10000 --shards 12 --sample-sizes 10000 \
  > "$LOG_DIR/prepare_n10000.log" 2>&1

pids=()
for shard in 00 01 02 03 04 05 06 07 08 09 10 11; do
  "$PY" -u D02_run_synthetic_grid.py \
    --manifest "$MANIFEST_DIR/n10000_${shard}.csv" \
    --out "$RUN_ROOT/synthetic/n10000_${shard}.csv" \
    --methods Oracle MNL L1-Lasso Sparse-DCM \
    --max-iter 50 \
    > "$LOG_DIR/n10000_${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

"$PY" D11_merge_result_shards.py \
  --inputs "$RUN_ROOT/synthetic/n10000_*.csv" \
  --out "$RUN_ROOT/synthetic/n10000_results.csv" \
  > "$LOG_DIR/merge_n10000.log" 2>&1
date -Is > "$RUN_ROOT/N10000_COMPLETED"
