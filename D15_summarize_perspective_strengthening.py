"""Summarize paired perspective-root strengthening experiments."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


GROUP_KEYS = ["N", "K"]


def _paired_frame(raw):
    required = {
        "scenario_id",
        "variant",
        "objective",
        "optimality_gap",
        "runtime_sec",
        "support_f1",
        "exact_recovery",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    raw = raw[raw["variant"].isin(["base", "perspective"])].copy()
    raw["relative_gap_pct"] = (
        100.0 * raw["optimality_gap"] / raw["objective"].abs()
    )
    values = [
        "objective",
        "relative_gap_pct",
        "runtime_sec",
        "support_f1",
        "exact_recovery",
    ]
    paired = raw.pivot(
        index=["scenario_id", *GROUP_KEYS],
        columns="variant",
        values=values,
    )
    paired.columns = [f"{metric}_{variant}" for metric, variant in paired.columns]
    paired = paired.reset_index()
    paired = paired.dropna(
        subset=[
            "relative_gap_pct_base",
            "relative_gap_pct_perspective",
            "runtime_sec_base",
            "runtime_sec_perspective",
        ]
    )
    paired["gap_reduction_pct"] = np.where(
        paired["relative_gap_pct_base"] > 0,
        100.0
        * (
            paired["relative_gap_pct_base"]
            - paired["relative_gap_pct_perspective"]
        )
        / paired["relative_gap_pct_base"],
        np.nan,
    )
    paired["runtime_change_pct"] = (
        100.0
        * (paired["runtime_sec_perspective"] - paired["runtime_sec_base"])
        / paired["runtime_sec_base"]
    )
    paired["objective_change"] = (
        paired["objective_perspective"] - paired["objective_base"]
    )
    return paired


def summarize(raw):
    paired = _paired_frame(raw)
    summary = (
        paired.groupby(GROUP_KEYS, as_index=False)
        .agg(
            scenarios=("scenario_id", "size"),
            gap_base_pct=("relative_gap_pct_base", "mean"),
            gap_perspective_pct=("relative_gap_pct_perspective", "mean"),
            gap_reduction_pct=("gap_reduction_pct", "mean"),
            runtime_base_sec=("runtime_sec_base", "mean"),
            runtime_perspective_sec=("runtime_sec_perspective", "mean"),
            runtime_change_pct=("runtime_change_pct", "mean"),
            f1_base=("support_f1_base", "mean"),
            f1_perspective=("support_f1_perspective", "mean"),
            exact_base=("exact_recovery_base", "mean"),
            exact_perspective=("exact_recovery_perspective", "mean"),
            objective_change=("objective_change", "mean"),
        )
        .sort_values(GROUP_KEYS)
    )
    return paired, summary


def write_latex(summary, path):
    lines = [
        r"\begin{tabular}{rrrrrrrr}",
        r"\toprule",
        (
            r"$N$ & $K$ & \multicolumn{2}{c}{Relative gap (\%)} "
            r"& Gap reduction (\%) & \multicolumn{2}{c}{Runtime (s)} "
            r"& \multicolumn{1}{c}{Support F1} \\"
        ),
        (
            r"\cmidrule(lr){3-4}\cmidrule(lr){6-7} "
            r"& & Base & Perspective & & Base & Perspective & Perspective \\"
        ),
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{int(row.N):,} & {int(row.K):,} & "
            f"{row.gap_base_pct:.1f} & {row.gap_perspective_pct:.1f} & "
            f"{row.gap_reduction_pct:.1f} & "
            f"{row.runtime_base_sec:.2f} & "
            f"{row.runtime_perspective_sec:.2f} & "
            f"{row.f1_perspective:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, nargs="+")
    parser.add_argument("--summary-out", required=True)
    parser.add_argument("--paired-out")
    parser.add_argument("--latex-out")
    return parser.parse_args()


def main(args):
    raw = pd.concat(
        [pd.read_csv(path) for path in args.input],
        ignore_index=True,
    )
    raw = raw.drop_duplicates(
        subset=["scenario_id", "variant"],
        keep="last",
    )
    paired, summary = summarize(raw)

    os.makedirs(os.path.dirname(args.summary_out), exist_ok=True)
    summary.to_csv(args.summary_out, index=False)
    if args.paired_out:
        os.makedirs(os.path.dirname(args.paired_out), exist_ok=True)
        paired.to_csv(args.paired_out, index=False)
    if args.latex_out:
        os.makedirs(os.path.dirname(args.latex_out), exist_ok=True)
        write_latex(summary, args.latex_out)

    print(summary.to_string(index=False))
    print(
        "\nOverall paired means:"
        f"\n  relative gap: {paired['relative_gap_pct_base'].mean():.3f}%"
        f" -> {paired['relative_gap_pct_perspective'].mean():.3f}%"
        f"\n  gap reduction: {paired['gap_reduction_pct'].mean():.3f}%"
        f"\n  runtime: {paired['runtime_sec_base'].mean():.3f}s"
        f" -> {paired['runtime_sec_perspective'].mean():.3f}s"
        f"\n  support F1: {paired['support_f1_base'].mean():.3f}"
        f" -> {paired['support_f1_perspective'].mean():.3f}"
    )


if __name__ == "__main__":
    main(parse_args())
