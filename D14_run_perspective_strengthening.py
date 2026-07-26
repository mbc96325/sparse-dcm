"""Run paired perspective-root strengthening diagnostics on synthetic data."""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from B02_sparse_DCM_outer_approximation import sparse_dcm_solver
from D02_run_synthetic_grid import load_scenario, stratified_split


VARIANTS = {
    "base": {
        "use_trust_region": True,
        "use_no_good_cuts": True,
        "use_safe_screening": False,
        "use_perspective_root": False,
        "use_fractional_root_cuts": False,
    },
    "perspective": {
        "use_trust_region": True,
        "use_no_good_cuts": True,
        "use_safe_screening": False,
        "use_perspective_root": True,
        "use_fractional_root_cuts": False,
    },
    "full": None,
}


def support_metrics(selected, truth):
    selected = set(map(int, selected))
    truth = set(map(int, truth))
    tp = len(selected & truth)
    fp = len(selected - truth)
    fn = len(truth - selected)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return precision, recall, f1, int(selected == truth)


def completed_keys(path):
    if not os.path.exists(path):
        return set()
    frame = pd.read_csv(path, usecols=["scenario_id", "variant"])
    return set(zip(frame["scenario_id"], frame["variant"]))


def append_row(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not os.path.exists(path),
        index=False,
    )


def run(args):
    manifest = pd.read_csv(args.manifest)
    if args.sample_sizes:
        manifest = manifest[manifest["N"].isin(args.sample_sizes)]
    if args.candidate_sizes:
        manifest = manifest[manifest["num_candidates"].isin(args.candidate_sizes)]
    if args.support_sizes:
        manifest = manifest[
            manifest["true_support_size"].isin(args.support_sizes)
        ]
    if args.rhos:
        manifest = manifest[manifest["feature_correlation"].isin(args.rhos)]
    if args.seeds:
        manifest = manifest[manifest["seed"].isin(args.seeds)]
    if args.limit:
        manifest = manifest.head(args.limit)
    manifest = manifest.reset_index(drop=True)

    done = set() if args.overwrite else completed_keys(args.out)
    for i, manifest_row in manifest.iterrows():
        sid = manifest_row["scenario_id"]
        (
            df,
            spec,
            param_names,
            _,
            true_active_idx,
            _,
        ) = load_scenario(manifest_row)
        train_df, _, _ = stratified_split(
            df, seed=2026 + int(manifest_row["seed"])
        )
        budget = (
            args.budget
            if args.budget is not None
            else int(manifest_row["true_support_size"])
        )

        for variant in args.variants:
            if (sid, variant) in done:
                continue
            print(
                f"\n===== [{i + 1}/{len(manifest)}] "
                f"{sid} | {variant} | L={budget} ====="
            )
            start = time.time()
            config = VARIANTS[variant]
            if variant == "full" and args.root_cuts is not None:
                config = {
                    "use_perspective_root": False,
                    "use_fractional_root_cuts": True,
                    "max_fractional_root_cuts": args.root_cuts,
                }
            s_opt, _, objective, _, stats = sparse_dcm_solver(
                train_df,
                spec,
                budget,
                greedy_start=False,
                rand_seed=int(manifest_row["seed"]) + 1,
                gamma=args.gamma,
                max_iter=args.max_iter,
                config=config,
                return_stats=True,
            )
            runtime = time.time() - start
            selected = np.flatnonzero(np.asarray(s_opt) > 0.5)
            precision, recall, f1, exact = support_metrics(
                selected, true_active_idx
            )
            row = {
                "scenario_id": sid,
                "variant": variant,
                "N": int(manifest_row["N"]),
                "K": int(manifest_row["num_candidates"]),
                "true_support_size": int(manifest_row["true_support_size"]),
                "rho": float(manifest_row["feature_correlation"]),
                "seed": int(manifest_row["seed"]),
                "budget": budget,
                "objective": objective,
                "support_precision": precision,
                "support_recall": recall,
                "support_f1": f1,
                "exact_recovery": exact,
                "selected_support": ";".join(map(str, selected)),
                "runtime_sec": runtime,
                **stats,
            }
            append_row(args.out, row)
            print(
                f"  {variant}: obj={objective:.6f}, f1={f1:.3f}, "
                f"fixed={stats['n_screened_zero'] + stats['n_screened_one']}, "
                f"gap={stats['optimality_gap']}, t={runtime:.2f}s"
            )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="synthetic_data/manifest.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANTS),
        default=list(VARIANTS),
    )
    parser.add_argument("--sample-sizes", type=int, nargs="+")
    parser.add_argument("--candidate-sizes", type=int, nargs="+")
    parser.add_argument("--support-sizes", type=int, nargs="+")
    parser.add_argument("--rhos", type=float, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--root-cuts", type=int)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
