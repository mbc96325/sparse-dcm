"""Merge resumable result shards and validate scenario-method uniqueness."""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd


def run(args):
    paths = sorted(
        {
            path
            for pattern in args.inputs
            for path in glob.glob(pattern)
        }
    )
    if not paths:
        raise FileNotFoundError(f"No result shards matched: {args.inputs}")

    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["_source_file"] = os.path.basename(path)
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True)

    required = {"scenario_id", "method"}
    missing = required - set(merged.columns)
    if missing:
        raise ValueError(f"Missing required result columns: {sorted(missing)}")

    duplicate = merged.duplicated(["scenario_id", "method"], keep=False)
    if duplicate.any():
        examples = merged.loc[
            duplicate, ["scenario_id", "method", "_source_file"]
        ].head(20)
        raise ValueError(
            "Duplicate scenario-method rows found:\n"
            + examples.to_string(index=False)
        )

    merged = (
        merged.drop(columns="_source_file")
        .sort_values(["scenario_id", "method"])
        .reset_index(drop=True)
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(
        f"Merged {len(paths)} shards -> {args.out}: "
        f"{len(merged)} rows, {merged['scenario_id'].nunique()} scenarios, "
        f"methods={sorted(merged['method'].unique())}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
