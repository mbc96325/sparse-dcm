"""Prepare deterministic manifest shards for the ssh-office experiment run."""

from __future__ import annotations

import argparse
import os

import pandas as pd


def write_shards(frame, out_dir, prefix, num_shards):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for shard in range(num_shards):
        path = os.path.join(out_dir, f"{prefix}_{shard:02d}.csv")
        frame.iloc[shard::num_shards].reset_index(drop=True).to_csv(path, index=False)
        paths.append(path)
    return paths


def run(args):
    manifest = pd.read_csv(args.manifest)
    if manifest["scenario_id"].duplicated().any():
        raise ValueError("The main manifest contains duplicate scenario IDs.")

    main_paths = write_shards(
        manifest, args.out_dir, "main", args.main_shards
    )

    ablation = manifest[
        (manifest["N"] == 5000)
        & (manifest["num_candidates"].isin([25, 50, 100, 250, 500]))
        & (manifest["true_support_size"] == 10)
        & (manifest["feature_correlation"] == 0.3)
        & (manifest["seed"].isin([0, 1, 2]))
    ].copy()
    if len(ablation) != 15:
        raise ValueError(f"Expected 15 ablation scenarios; found {len(ablation)}.")
    ablation_paths = write_shards(
        ablation, args.out_dir, "ablation", args.ablation_shards
    )

    big_m = manifest[
        (manifest["N"].isin([500, 1000]))
        & (manifest["num_candidates"].isin([25, 50, 100]))
        & (manifest["true_support_size"] == 10)
        & (manifest["feature_correlation"].isin([0.0, 0.3, 0.6, 0.8]))
        & (manifest["seed"].isin([0, 1, 2]))
    ].copy()
    if len(big_m) != 72:
        raise ValueError(f"Expected 72 Big-M scenarios; found {len(big_m)}.")
    big_m_paths = write_shards(
        big_m, args.out_dir, "bigm", args.big_m_shards
    )

    print(
        f"main={len(manifest)} ({len(main_paths)} shards), "
        f"ablation={len(ablation)} ({len(ablation_paths)} shards), "
        f"bigm={len(big_m)} ({len(big_m_paths)} shards)"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="synthetic_data/manifest.csv")
    parser.add_argument("--out-dir", default="synthetic_data/office_manifests")
    parser.add_argument("--main-shards", type=int, default=8)
    parser.add_argument("--ablation-shards", type=int, default=3)
    parser.add_argument("--big-m-shards", type=int, default=6)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
