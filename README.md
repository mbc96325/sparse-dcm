# Sparse-DCM

This repository contains the implementation and experiment scripts accompanying
the paper *Discrete Choice Models with Exact Parameter Sparsity*. Sparse-DCM
estimates multinomial discrete choice models under an explicit cardinality
constraint using a perspective-root strengthened outer-approximation algorithm.

The repository is code-only. Raw and processed datasets, solver logs, numerical
results, and manuscript files are intentionally excluded.

## Environment

The reported experiments used Python 3.12.3, CVXPY 1.9.2, and Gurobi 13.0.2.
A working Gurobi installation and license are required for the
outer-approximation master problems.

To reproduce the server layout used by the experiment driver:

```bash
export BASE="$HOME/Research/sparse_dcm_ijoc_experiments"
mkdir -p "$BASE"
git clone https://github.com/mbc96325/sparse-dcm.git "$BASE/code"
python3.12 -m venv "$BASE/.venv"
"$BASE/.venv/bin/python" -m pip install --upgrade pip
"$BASE/.venv/bin/python" -m pip install -r "$BASE/code/requirements.txt"
```

The exact Python packages used in an authoritative run are also written to
`outputs/<run-id>/environment_freeze.txt`.

## Main workflow

The full computational workflow generates the synthetic grid, runs the main
benchmarks and ablation study, evaluates the real datasets, and creates the
summary tables and figures:

```bash
BASE="$HOME/Research/sparse_dcm_ijoc_experiments" \
  bash "$BASE/code/run_office_experiments.sh"
```

Outputs are stored under `outputs/<run-id>/`, logs under `logs/<run-id>/`, and
the latest run identifier under `run_state/latest_run.txt`. Independent
scenarios are parallelized by the driver; each Gurobi master is restricted to
one thread.

For a smaller synthetic-only run:

```bash
cd "$BASE/code"
"$BASE/.venv/bin/python" D01_generate_pure_synthetic_dcm.py \
  --grid pilot --out-dir synthetic_data
"$BASE/.venv/bin/python" D02_run_synthetic_grid.py \
  --manifest synthetic_data/manifest.csv \
  --out "$BASE/outputs/pilot/synthetic_results.csv"
```

## Data

Synthetic datasets are generated locally by
`D01_generate_pure_synthetic_dcm.py`; no external data are required.

The 12 public non-transport datasets distributed through the CRAN packages
`mlogit` and `bayesm` can be downloaded and prepared with:

```bash
cd "$BASE/code"
"$BASE/.venv/bin/python" D07_prepare_external_choice_data.py \
  --out-dir real_data/external_choice
```

The Swissmetro, London Passenger Mode Choice, and NHTS trip-purpose files are
not redistributed. The real-data runner expects them at:

```text
swiss_data/swissmetro_all_samples.csv
swiss_data/Model_specification.pkl
real_data/london_lpmc/data_London.csv
real_data/nhts_trip_purpose/data_trip_purpose_50k.csv
```

Dataset provenance and construction details are documented in the electronic
companion to the paper.

## Code map

- `B01_lasso_baseline.py`: L1-penalized MNL benchmark and post-selection refit.
- `B02_sparse_DCM_outer_approximation.py`: perspective-root strengthened
  Sparse-DCM outer approximation.
- `B03_big_M_baseline.py`: direct big-M benchmark implemented through CVXPY.
- `D00_common.py`: shared model, metric, and result-schema utilities.
- `D01_generate_pure_synthetic_dcm.py`: synthetic data generator.
- `D02_run_synthetic_grid.py`: synthetic benchmark and ablation runner.
- `D03_gradient_benchmark.py`: primal residual-gradient timing benchmark.
- `D05_run_real_data.py`: real-data experiment runner.
- `D14_run_perspective_strengthening.py`: paired root-strengthening experiment.
- `D15_summarize_perspective_strengthening.py`: strengthening summary tables.
- `D16_merge_strengthened_main_results.py`: validated replacement of legacy
  method rows after a method-only rerun.
- `D17_rerun_bigm_changed_budgets.py`: targeted Big-M reruns when the
  strengthened method selects a different validation-tuned budget.
- `D99_summarize_experiments.py`: tables and summary figures.
- `test_strengthening_certificates.py`: certificate, selector-elimination, and
  bound tests.
- `run_office_experiments.sh`: complete reproducible experiment driver.

The `A*` and `C*` scripts retain earlier Swissmetro and cross-validation
workflows. The `D*` scripts are the current manuscript workflow.
