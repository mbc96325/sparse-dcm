"""Filter a synthetic manifest and write deterministic round-robin shards."""

from __future__ import annotations

import argparse
import os

import pandas as pd


def run(args):
    manifest = pd.read_csv(args.manifest)
    subset = manifest.copy()
    if args.sample_sizes:
        subset = subset[subset["N"].isin(args.sample_sizes)]
    if args.candidate_sizes:
        subset = subset[subset["num_candidates"].isin(args.candidate_sizes)]
    subset = subset.reset_index(drop=True)
    if subset.empty:
        raise ValueError("The requested manifest subset is empty.")

    os.makedirs(args.out_dir, exist_ok=True)
    for shard in range(args.shards):
        path = os.path.join(args.out_dir, f"{args.prefix}_{shard:02d}.csv")
        subset.iloc[shard::args.shards].reset_index(drop=True).to_csv(path, index=False)
    print(f"{len(subset)} scenarios -> {args.shards} {args.prefix} shards")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="synthetic_data/manifest.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--sample-sizes", type=int, nargs="*")
    parser.add_argument("--candidate-sizes", type=int, nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
