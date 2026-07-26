"""Focused diagnostic for no-good cuts in Sparse-DCM.

This runner isolates the effect of no-good cuts by fixing the sparsity level to
the known synthetic true support and comparing the full method against the same
trust-region method with no-good cuts disabled. It also records support-repeat
counts, which expose cycling even when the final incumbent support is good.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

import D00_common as C
from B01_lasso_baseline import refit_mnl_on_support
from B02_sparse_DCM_outer_approximation import sparse_dcm_solver
from D02_run_synthetic_grid import (
    add_prediction_metrics,
    load_scenario,
    score_support,
    stratified_split,
)


VARIANTS = [
    ("SDCM (no NoGood)", {"use_trust_region": True, "use_no_good_cuts": False}),
    ("SDCM", None),
]


def existing_keys(path):
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path, usecols=["scenario_id", "method"])
    return set(zip(df["scenario_id"], df["method"]))


def run_variant(manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params,
                method, config, gamma, max_iter):
    train_df, _, _ = splits
    X_tr, Y_tr, _ = C.build_feature_tensor(train_df, spec)
    K = len(param_names)
    target_m = int(manifest_row["true_support_size"])

    t0 = time.time()
    s_opt, _, _, _, stats = sparse_dcm_solver(
        train_df,
        spec,
        target_m,
        greedy_start=False,
        rand_seed=int(manifest_row["seed"]) + 1,
        gamma=gamma,
        max_iter=max_iter,
        config=config,
        return_stats=True,
    )
    runtime = time.time() - t0

    support = np.where(np.asarray(s_opt) == 1)[0]
    beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, support, np.zeros(K), K)

    row = {
        "scenario_id": manifest_row["scenario_id"],
        "method": method,
        "seed": int(manifest_row["seed"]),
        "n_train": len(train_df),
        "num_alternatives": int(manifest_row["num_alternatives"]),
        "num_candidates": int(manifest_row["num_candidates"]),
        "true_support_size": target_m,
        "feature_correlation": float(manifest_row["feature_correlation"]),
        "signal_scale": manifest_row["signal_scale"],
        "target_support_size": target_m,
        "gamma": gamma,
        "runtime_sec": round(runtime, 4),
        "n_master_solves": stats["n_master_solves"],
        "n_primal_solves": stats["n_primal_solves"],
        "n_oa_cuts": stats["n_oa_cuts"],
        "n_unique_supports": stats["n_unique_supports"],
        "n_repeated_supports": stats["n_repeated_supports"],
        "n_rejected_supports": stats["n_rejected_supports"],
        "n_no_good_cuts": stats["n_no_good_cuts"],
        "optimality_gap": stats["optimality_gap"],
        "status": stats["status"],
    }
    row.update(score_support(beta_full, param_names, true_params, beta_true, true_active_idx))
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    if isinstance(row.get("selected_params"), list):
        row["selected_params"] = ";".join(row["selected_params"])
    return row


def append_rows(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df = pd.DataFrame(rows)
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)


def run(args):
    manifest = pd.read_csv(args.manifest)
    if args.limit:
        manifest = manifest.head(args.limit)
    done = set() if args.overwrite else existing_keys(args.out)

    for i, manifest_row in manifest.iterrows():
        sid = manifest_row["scenario_id"]
        print(f"\n===== [{i + 1}/{len(manifest)}] {sid} =====")
        df, spec, param_names, beta_true, true_active_idx, true_params = load_scenario(manifest_row)
        splits = stratified_split(df, seed=2026 + int(manifest_row["seed"]))
        rows = []
        for method, config in VARIANTS:
            if (sid, method) in done:
                print(f"  skip existing {method}")
                continue
            row = run_variant(
                manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params,
                method=method, config=config, gamma=args.gamma, max_iter=args.max_iter,
            )
            rows.append(row)
            print(
                f"  {method:<18} f1={row['support_f1']:.3f} exact={row['exact_recovery']} "
                f"repeat={row['n_repeated_supports']} unique={row['n_unique_supports']} "
                f"gap={row['optimality_gap']:.2f} t={row['runtime_sec']}s"
            )
        if rows:
            append_rows(rows, args.out)


def parse_args():
    parser = argparse.ArgumentParser(description="Run no-good-cut Sparse-DCM diagnostic.")
    parser.add_argument("--manifest", default="synthetic_data/manifest_ablation_expanded_20260630.csv")
    parser.add_argument("--out", default="../outputs/synthetic/no_good_ablation_diagnostic_20260701.csv")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
