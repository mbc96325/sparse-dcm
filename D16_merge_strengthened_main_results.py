"""Replace legacy Sparse-DCM rows with perspective-root results."""

from __future__ import annotations

import argparse
import os

import pandas as pd


DEFAULT_EXPECTED_METHODS = ["Oracle", "MNL", "L1-Lasso", "Sparse-DCM"]


def run(args):
    legacy = pd.read_csv(args.legacy_results)
    strengthened = pd.concat(
        [pd.read_csv(path) for path in args.strengthened_results],
        ignore_index=True,
    )
    expected_methods = set(args.expected_methods)
    replace_methods = set(args.replace_methods)

    unexpected = set(strengthened["method"].unique()) - replace_methods
    if unexpected:
        raise ValueError(
            f"Strengthened input contains unexpected methods: {sorted(unexpected)}"
        )
    if strengthened.duplicated(["scenario_id", "method"]).any():
        raise ValueError("Strengthened input contains duplicate scenario-method rows.")

    if args.restrict_to_legacy_scenarios:
        strengthened = strengthened[
            strengthened["scenario_id"].isin(legacy["scenario_id"].unique())
        ].copy()

    replacement_keys = pd.MultiIndex.from_frame(
        strengthened[["scenario_id", "method"]]
    )
    legacy_keys = pd.MultiIndex.from_frame(legacy[["scenario_id", "method"]])
    legacy = legacy[~legacy_keys.isin(replacement_keys)].copy()
    merged = pd.concat([legacy, strengthened], ignore_index=True)
    if merged.duplicated(["scenario_id", "method"]).any():
        raise ValueError("Merged output contains duplicate scenario-method rows.")

    scenario_methods = merged.groupby("scenario_id")["method"].agg(set)
    invalid = scenario_methods[
        scenario_methods.map(lambda methods: methods != expected_methods)
    ]
    if not invalid.empty:
        raise ValueError(
            "Scenarios with incomplete method sets:\n"
            + invalid.head(20).to_string()
        )
    if len(scenario_methods) != args.expected_scenarios:
        raise ValueError(
            f"Expected {args.expected_scenarios} scenarios; "
            f"found {len(scenario_methods)}."
        )

    merged = merged.sort_values(
        ["n_train", "num_candidates", "scenario_id", "method"]
    ).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(
        f"{len(merged)} rows, {len(scenario_methods)} complete scenarios "
        f"-> {args.out}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-results", required=True)
    parser.add_argument("--strengthened-results", required=True, nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-scenarios", type=int, default=1200)
    parser.add_argument(
        "--expected-methods",
        nargs="+",
        default=DEFAULT_EXPECTED_METHODS,
    )
    parser.add_argument(
        "--replace-methods",
        nargs="+",
        default=["Sparse-DCM"],
    )
    parser.add_argument(
        "--restrict-to-legacy-scenarios",
        action="store_true",
        help="Keep strengthened rows only for scenario IDs present in the legacy file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
