"""Merge a missing Sparse-DCM M=10 candidate run into synthetic results.

The main synthetic result file stores one validation-selected Sparse-DCM row per
scenario. If the original candidate grid omitted M=10, we can add a separate run
with only M=10 and then reselect between the old incumbent and the new M=10 row
using validation log-likelihood.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Merge Sparse-DCM M=10 candidate rows.")
    parser.add_argument("--base", default="../outputs/synthetic/synthetic_results.csv")
    parser.add_argument("--m10", default="../outputs/synthetic/sparse_m10_results.csv")
    parser.add_argument("--out", default="../outputs/synthetic/synthetic_results_with_m10.csv")
    parser.add_argument("--replacements", default="../outputs/synthetic/sparse_m10_replacements.csv")
    return parser.parse_args()


def run(args):
    base = pd.read_csv(args.base)
    m10 = pd.read_csv(args.m10)

    sparse_base = base[base["method"] == "Sparse-DCM"].copy()
    nonsparse = base[base["method"] != "Sparse-DCM"].copy()
    sparse_m10 = m10[m10["method"] == "Sparse-DCM"].copy()

    if sparse_base.empty:
        raise ValueError("No Sparse-DCM rows found in base results.")
    if sparse_m10.empty:
        raise ValueError("No Sparse-DCM rows found in M=10 results.")

    sparse_base = sparse_base.set_index("scenario_id", drop=False)
    sparse_m10 = sparse_m10.set_index("scenario_id", drop=False)

    missing = sorted(set(sparse_base.index) - set(sparse_m10.index))
    if missing:
        raise ValueError(f"M=10 results missing {len(missing)} scenarios; first few: {missing[:5]}")

    sparse_m10 = sparse_m10.loc[sparse_base.index]
    old_val = pd.to_numeric(sparse_base["val_log_likelihood"], errors="coerce")
    new_val = pd.to_numeric(sparse_m10["val_log_likelihood"], errors="coerce")
    use_m10 = new_val > old_val

    merged_sparse = sparse_base.copy()
    merged_sparse.loc[use_m10, :] = sparse_m10.loc[use_m10, :]
    merged = pd.concat([nonsparse, merged_sparse.reset_index(drop=True)], ignore_index=True)

    method_order = {"Oracle": 0, "MNL": 1, "L1-Lasso": 2, "Sparse-DCM": 3}
    merged["_method_order"] = merged["method"].map(method_order).fillna(99)
    merged = merged.sort_values(["scenario_id", "_method_order"]).drop(columns="_method_order")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    merged.to_csv(args.out, index=False)

    replacements = pd.DataFrame({
        "scenario_id": sparse_base.index,
        "old_target_support_size": sparse_base["target_support_size"].to_numpy(),
        "old_val_log_likelihood": old_val.to_numpy(),
        "m10_val_log_likelihood": new_val.to_numpy(),
        "use_m10": use_m10.to_numpy(),
    })
    replacements = replacements[replacements["use_m10"]].copy()
    replacements.to_csv(args.replacements, index=False)

    print(f"Base rows: {len(base)}")
    print(f"M=10 candidate rows: {len(sparse_m10)}")
    print(f"Replaced Sparse-DCM rows: {int(use_m10.sum())}")
    print(f"Merged rows: {len(merged)} -> {args.out}")
    print(f"Replacement audit -> {args.replacements}")


if __name__ == "__main__":
    run(parse_args())
