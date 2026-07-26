"""Rerun Big-M only where the strengthened Sparse-DCM selects a new budget."""

from __future__ import annotations

import argparse
import os

import pandas as pd

import D00_common as C
from D02_run_synthetic_grid import (
    load_scenario,
    run_big_m,
    stratified_split,
)


def load_many(paths):
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def completed_scenarios(path):
    if not os.path.exists(path):
        return set()
    frame = pd.read_csv(path, usecols=["scenario_id", "method"])
    return set(frame.loc[frame["method"] == "BigM-MINLP", "scenario_id"])


def run(args):
    manifest = load_many(args.manifests).drop_duplicates("scenario_id")
    sparse = load_many(args.sparse_results)
    sparse = sparse[sparse["method"] == "Sparse-DCM"].copy()
    if sparse.duplicated("scenario_id").any():
        raise ValueError("Sparse-DCM inputs contain duplicate scenarios.")

    legacy = pd.read_csv(args.legacy_bigm)
    legacy = legacy[legacy["method"] == "BigM-MINLP"].copy()
    selected_budget = sparse.set_index("scenario_id")["target_support_size"]
    legacy_budget = legacy.set_index("scenario_id")["target_support_size"]
    shared = selected_budget.index.intersection(legacy_budget.index)
    changed = {
        scenario_id
        for scenario_id in shared
        if int(selected_budget[scenario_id]) != int(legacy_budget[scenario_id])
    }
    if args.scenario_ids:
        changed &= set(args.scenario_ids)

    available = set(manifest["scenario_id"])
    missing = changed - available
    if missing:
        raise ValueError(
            "Changed scenarios missing from manifests: "
            + ", ".join(sorted(missing))
        )

    done = set() if args.overwrite else completed_scenarios(args.out)
    selected_rows = manifest[manifest["scenario_id"].isin(changed)].copy()
    selected_rows = selected_rows.sort_values("scenario_id").reset_index(drop=True)
    print(
        f"{len(changed)} changed budgets; "
        f"{len(selected_rows) - len(done & changed)} reruns remain."
    )

    for index, manifest_row in selected_rows.iterrows():
        scenario_id = manifest_row["scenario_id"]
        if scenario_id in done:
            continue
        (
            frame,
            specification,
            parameter_names,
            beta_true,
            true_active,
            true_parameters,
        ) = load_scenario(manifest_row)
        splits = stratified_split(
            frame,
            seed=2026 + int(manifest_row["seed"]),
        )
        budget = int(selected_budget[scenario_id])
        print(
            f"\n===== [{index + 1}/{len(selected_rows)}] "
            f"{scenario_id} | L={budget} ====="
        )
        row = run_big_m(
            manifest_row,
            splits,
            specification,
            parameter_names,
            beta_true,
            true_active,
            true_parameters,
            target_m=budget,
            gamma=args.gamma,
            time_budget=args.time_budget,
        )
        C.write_results([row], args.out, append=True)
        print(
            f"  BigM-MINLP status={row['status']} "
            f"f1={row['support_f1']} t={row['runtime_sec']}s"
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, nargs="+")
    parser.add_argument("--sparse-results", required=True, nargs="+")
    parser.add_argument("--legacy-bigm", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenario-ids", nargs="+")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--time-budget", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
