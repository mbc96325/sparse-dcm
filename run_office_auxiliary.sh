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

mkdir -p "$RUN_ROOT"/{ablation,bigm,gradient,real} "$LOG_DIR"
cd "$BASE/code"

# The main orchestrator creates these deterministic shards immediately before
# launching the main grid. Waiting for the last shard avoids concurrent writes.
until [[ -s "$MANIFEST_DIR/main_07.csv" && -s "$MANIFEST_DIR/bigm_05.csv" ]]; do
  sleep 5
done

run_ablation() {
  local pids=()
  for shard in 00 01 02; do
    "$PY" -u D02_run_synthetic_grid.py \
      --manifest "$MANIFEST_DIR/ablation_${shard}.csv" \
      --out "$RUN_ROOT/ablation/ablation_${shard}.csv" \
      --methods __none__ --ablation --max-iter 50 \
      > "$LOG_DIR/ablation_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  "$PY" D11_merge_result_shards.py \
    --inputs "$RUN_ROOT/ablation/ablation_*.csv" \
    --out "$RUN_ROOT/ablation/ablation_results.csv" \
    > "$LOG_DIR/merge_ablation_aux.log" 2>&1
}

run_bigm() {
  local pids=()
  for shard in 00 01 02 03 04 05; do
    "$PY" -u D02_run_synthetic_grid.py \
      --manifest "$MANIFEST_DIR/bigm_${shard}.csv" \
      --out "$RUN_ROOT/bigm/bigm_${shard}.csv" \
      --methods Sparse-DCM BigM-MINLP \
      --max-iter 50 --big-m-max-k 100 --big-m-time-budget 300 \
      > "$LOG_DIR/bigm_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  "$PY" D11_merge_result_shards.py \
    --inputs "$RUN_ROOT/bigm/bigm_*.csv" \
    --out "$RUN_ROOT/bigm/bigm_results.csv" \
    > "$LOG_DIR/merge_bigm_aux.log" 2>&1
}

run_real() {
  local prepared_count
  local pids=()
  prepared_count="$(find real_data/external_choice/prepared -maxdepth 1 -name '*.csv' 2>/dev/null | wc -l)"
  if [[ "$prepared_count" -lt 12 ]]; then
    "$PY" -u D07_prepare_external_choice_data.py \
      --out-dir real_data/external_choice \
      > "$LOG_DIR/prepare_real_data.log" 2>&1
  fi
  for seed in 0 1 2 3 4; do
    "$PY" -u D05_run_real_data.py \
      --seeds "$seed" \
      --out "$RUN_ROOT/real/real_seed${seed}.csv" \
      --max-iter 30 \
      > "$LOG_DIR/real_seed${seed}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  "$PY" D11_merge_result_shards.py \
    --inputs "$RUN_ROOT/real/real_seed*.csv" \
    --out "$RUN_ROOT/real/real_results.csv" \
    > "$LOG_DIR/merge_real_aux.log" 2>&1
}

run_ablation &
ablation_pid="$!"
run_bigm &
bigm_pid="$!"
run_real &
real_pid="$!"

wait "$ablation_pid"
wait "$bigm_pid"
wait "$real_pid"
date -Is > "$RUN_ROOT/AUX_COMPLETED"
