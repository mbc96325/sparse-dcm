"""Merge the head and N=10,000 synthetic shards with strict completeness checks."""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd


EXPECTED_METHODS = {"Oracle", "MNL", "L1-Lasso", "Sparse-DCM"}


def read_glob(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matched {pattern!r}.")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def run(args):
    head = read_glob(args.head_glob)
    tail = read_glob(args.tail_glob)
    head_n = head["n_train"] + head["n_val"] + head["n_test"]
    tail_n = tail["n_train"] + tail["n_val"] + tail["n_test"]
    head = head[head_n < args.split_sample_size].copy()
    tail = tail[tail_n == args.split_sample_size].copy()

    merged = pd.concat([head, tail], ignore_index=True)
    key = ["scenario_id", "method"]
    if merged.duplicated(key).any():
        duplicates = merged.loc[merged.duplicated(key, keep=False), key]
        raise ValueError(f"Duplicate scenario-method rows:\n{duplicates.head(20)}")

    scenario_methods = merged.groupby("scenario_id")["method"].agg(set)
    invalid = scenario_methods[scenario_methods.map(lambda methods: methods != EXPECTED_METHODS)]
    if not invalid.empty:
        raise ValueError(f"Scenarios with incomplete method sets:\n{invalid.head(20)}")
    if len(scenario_methods) != args.expected_scenarios:
        raise ValueError(
            f"Expected {args.expected_scenarios} scenarios; found {len(scenario_methods)}."
        )

    merged = merged.sort_values(
        ["n_train", "n_val", "n_test", "num_candidates", "scenario_id", "method"]
    ).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(f"{len(merged)} rows, {len(scenario_methods)} complete scenarios -> {args.out}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-glob", required=True)
    parser.add_argument("--tail-glob", required=True)
    parser.add_argument("--split-sample-size", type=int, default=10000)
    parser.add_argument("--expected-scenarios", type=int, default=1200)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
