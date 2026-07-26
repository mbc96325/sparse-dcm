#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-$HOME/Research/sparse_dcm_ijoc_experiments}"
PY="${PY:-$BASE/.venv/bin/python}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="$BASE/outputs/$RUN_ID"
MANIFEST_DIR="$BASE/code/synthetic_data/office_manifests"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$RUN_ROOT"/{synthetic,ablation,bigm,gradient,real,tables,figures}
mkdir -p "$RUN_ROOT/strengthening"
mkdir -p "$BASE/logs/$RUN_ID" "$BASE/run_state"
printf '%s\n' "$RUN_ID" > "$BASE/run_state/latest_run.txt"
"$PY" -m pip freeze > "$RUN_ROOT/environment_freeze.txt"

cd "$BASE/code"

if [[ ! -f synthetic_data/manifest.csv ]] || [[ "$(wc -l < synthetic_data/manifest.csv)" -ne 1201 ]]; then
  "$PY" -u D01_generate_pure_synthetic_dcm.py \
    --grid main --out-dir synthetic_data \
    > "$BASE/logs/$RUN_ID/generate_main.log" 2>&1
fi

"$PY" D10_prepare_office_manifests.py \
  --manifest synthetic_data/manifest.csv \
  --out-dir "$MANIFEST_DIR" \
  > "$BASE/logs/$RUN_ID/prepare_manifests.log" 2>&1

run_main_shard() {
  local shard="$1"
  "$PY" -u D02_run_synthetic_grid.py \
    --manifest "$MANIFEST_DIR/main_${shard}.csv" \
    --out "$RUN_ROOT/synthetic/main_${shard}.csv" \
    --methods Oracle MNL L1-Lasso Sparse-DCM \
    --max-iter 50 \
    > "$BASE/logs/$RUN_ID/main_${shard}.log" 2>&1
}

main_pids=()
for shard in 00 01 02 03 04 05 06 07; do
  run_main_shard "$shard" &
  main_pids+=("$!")
done
for pid in "${main_pids[@]}"; do
  wait "$pid"
done

"$PY" D11_merge_result_shards.py \
  --inputs "$RUN_ROOT/synthetic/main_*.csv" \
  --out "$RUN_ROOT/synthetic/synthetic_results.csv" \
  > "$BASE/logs/$RUN_ID/merge_main.log" 2>&1

run_ablation_shard() {
  local shard="$1"
  "$PY" -u D02_run_synthetic_grid.py \
    --manifest "$MANIFEST_DIR/ablation_${shard}.csv" \
    --out "$RUN_ROOT/ablation/ablation_${shard}.csv" \
    --methods __none__ --ablation --max-iter 50 \
    > "$BASE/logs/$RUN_ID/ablation_${shard}.log" 2>&1
}

ablation_pids=()
for shard in 00 01 02; do
  run_ablation_shard "$shard" &
  ablation_pids+=("$!")
done
for pid in "${ablation_pids[@]}"; do
  wait "$pid"
done

"$PY" D11_merge_result_shards.py \
  --inputs "$RUN_ROOT/ablation/ablation_*.csv" \
  --out "$RUN_ROOT/ablation/ablation_results.csv" \
  > "$BASE/logs/$RUN_ID/merge_ablation.log" 2>&1

"$PY" -u D14_run_perspective_strengthening.py \
  --out "$RUN_ROOT/strengthening/perspective_strengthening.csv" \
  --variants base perspective \
  --sample-sizes 500 5000 10000 \
  --candidate-sizes 25 100 500 \
  --support-sizes 10 --rhos 0.3 --seeds 0 1 2 3 4 \
  --max-iter 50 \
  > "$BASE/logs/$RUN_ID/perspective_strengthening.log" 2>&1
"$PY" D15_summarize_perspective_strengthening.py \
  --input "$RUN_ROOT/strengthening/perspective_strengthening.csv" \
  --summary-out "$RUN_ROOT/strengthening/perspective_strengthening_summary.csv" \
  --paired-out "$RUN_ROOT/strengthening/perspective_strengthening_paired.csv" \
  --latex-out "$RUN_ROOT/strengthening/perspective_strengthening_table.tex" \
  > "$BASE/logs/$RUN_ID/summarize_perspective_strengthening.log" 2>&1

"$PY" -u D03_gradient_benchmark.py \
  --sizes 500 1000 2000 5000 10000 \
  --Ks 50 100 250 --rhos 0.0 0.3 0.6 \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --out-dir "$RUN_ROOT/gradient" \
  > "$BASE/logs/$RUN_ID/gradient.log" 2>&1

run_bigm_shard() {
  local shard="$1"
  "$PY" -u D02_run_synthetic_grid.py \
    --manifest "$MANIFEST_DIR/bigm_${shard}.csv" \
    --out "$RUN_ROOT/bigm/bigm_${shard}.csv" \
    --methods Sparse-DCM BigM-MINLP \
    --max-iter 50 --big-m-max-k 100 --big-m-time-budget 300 \
    > "$BASE/logs/$RUN_ID/bigm_${shard}.log" 2>&1
}

bigm_pids=()
for shard in 00 01 02 03 04 05; do
  run_bigm_shard "$shard" &
  bigm_pids+=("$!")
done
for pid in "${bigm_pids[@]}"; do
  wait "$pid"
done

"$PY" D11_merge_result_shards.py \
  --inputs "$RUN_ROOT/bigm/bigm_*.csv" \
  --out "$RUN_ROOT/bigm/bigm_results.csv" \
  > "$BASE/logs/$RUN_ID/merge_bigm.log" 2>&1

prepared_count="$(find real_data/external_choice/prepared -maxdepth 1 -name '*.csv' 2>/dev/null | wc -l)"
if [[ "$prepared_count" -lt 12 ]]; then
  "$PY" -u D07_prepare_external_choice_data.py \
    --out-dir real_data/external_choice \
    > "$BASE/logs/$RUN_ID/prepare_real_data.log" 2>&1
fi

run_real_seed() {
  local seed="$1"
  "$PY" -u D05_run_real_data.py \
    --seeds "$seed" \
    --out "$RUN_ROOT/real/real_seed${seed}.csv" \
    --max-iter 30 \
    > "$BASE/logs/$RUN_ID/real_seed${seed}.log" 2>&1
}

real_pids=()
for seed in 0 1 2 3 4; do
  run_real_seed "$seed" &
  real_pids+=("$!")
done
for pid in "${real_pids[@]}"; do
  wait "$pid"
done

"$PY" D11_merge_result_shards.py \
  --inputs "$RUN_ROOT/real/real_seed*.csv" \
  --out "$RUN_ROOT/real/real_results.csv" \
  > "$BASE/logs/$RUN_ID/merge_real.log" 2>&1

"$PY" D99_summarize_experiments.py \
  --results "$RUN_ROOT/synthetic/synthetic_results.csv" \
  --out-dir "$RUN_ROOT" \
  > "$BASE/logs/$RUN_ID/summarize_main.log" 2>&1
"$PY" D99_summarize_experiments.py \
  --results "$RUN_ROOT/ablation/ablation_results.csv" \
  --out-dir "$RUN_ROOT/ablation" \
  > "$BASE/logs/$RUN_ID/summarize_ablation.log" 2>&1
"$PY" D04_summarize_bigm.py \
  --expanded-results "$RUN_ROOT/bigm/bigm_results.csv" \
  --pilot-results /dev/null --additional-results \
  --out-dir "$RUN_ROOT/bigm" \
  > "$BASE/logs/$RUN_ID/summarize_bigm.log" 2>&1
"$PY" D06_summarize_real_results.py \
  --results "$RUN_ROOT/real/real_results.csv" \
  --out-dir "$RUN_ROOT/real" \
  > "$BASE/logs/$RUN_ID/summarize_real.log" 2>&1
"$PY" D04_plot_runtime_by_N_rho_nature.py \
  --csv "$RUN_ROOT/synthetic/synthetic_results.csv" \
  --out-base "$RUN_ROOT/figures/sparse_dcm_runtime_vs_N_rho" \
  > "$BASE/logs/$RUN_ID/plot_runtime.log" 2>&1
"$PY" D03_plot_gradient_speedup_nature.py \
  --csv "$RUN_ROOT/gradient/tables/gradient_benchmark.csv" \
  --out-base "$RUN_ROOT/figures/sparse_dcm_gradient_speedup_vs_N" \
  > "$BASE/logs/$RUN_ID/plot_gradient.log" 2>&1

date -Is > "$RUN_ROOT/COMPLETED"
printf 'completed run %s\n' "$RUN_ID"
