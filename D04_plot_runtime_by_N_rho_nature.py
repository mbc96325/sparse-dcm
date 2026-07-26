"""Nature-style runtime plot over sample size and feature correlation.

The figure summarizes the remote synthetic grid for the manuscript runtime
diagnostic. It uses total sample size on the x-axis, one panel per correlation
level, and one curve per non-oracle method. Candidate dimension, support size,
and random seed are aggregated within each panel.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


PALETTE = {
    "MNL": "#4C78A8",
    "L1-Lasso": "#B45F06",
    "Sparse-DCM": "#146C43",
    "text": "#272727",
    "axis": "#4D4D4D",
    "grid": "#D8D8D8",
}

METHOD_ORDER = ["MNL", "L1-Lasso", "Sparse-DCM"]
METHOD_MARKERS = {"MNL": "s", "L1-Lasso": "^", "Sparse-DCM": "o"}


def apply_publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": PALETTE["axis"],
        "xtick.color": PALETTE["axis"],
        "ytick.color": PALETTE["axis"],
        "axes.labelcolor": PALETTE["text"],
        "text.color": PALETTE["text"],
        "legend.frameon": False,
    })


def aggregate_runtime(df):
    return (
        df.groupby(["feature_correlation", "method", "N"], as_index=False)
        .agg(
            mean_runtime=("runtime_sec", "mean"),
            q25_runtime=("runtime_sec", lambda x: np.percentile(x, 25)),
            q75_runtime=("runtime_sec", lambda x: np.percentile(x, 75)),
            runs=("runtime_sec", "size"),
        )
        .sort_values(["feature_correlation", "method", "N"])
    )


def load_summary(csv_path):
    df = pd.read_csv(csv_path)
    required = {
        "method",
        "n_train",
        "n_val",
        "n_test",
        "feature_correlation",
        "runtime_sec",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df[df["method"].isin(METHOD_ORDER)].copy()
    df["N"] = df["n_train"] + df["n_val"] + df["n_test"]
    df["runtime_sec"] = pd.to_numeric(df["runtime_sec"], errors="coerce")
    df = df[df["runtime_sec"] > 0]

    agg = aggregate_runtime(df)
    return df, agg


def plot_runtime_grid(df, agg, out_base):
    apply_publication_style()
    rho_values = sorted(agg["feature_correlation"].unique())
    ncols = len(rho_values)
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(max(5.6, 1.85 * ncols), 2.9),
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.065, right=0.995, top=0.88, bottom=0.30, wspace=0.12)
    axes = np.atleast_1d(axes)

    ymin = max(1e-3, agg["q25_runtime"].min() * 0.55)
    ymax = max(agg["q75_runtime"].max(), agg["mean_runtime"].max()) * 1.8

    for ax, rho in zip(axes, rho_values):
        rho_sub = agg[agg["feature_correlation"] == rho]
        x_ticks = sorted(rho_sub["N"].unique())
        x_lookup = {value: idx for idx, value in enumerate(x_ticks)}
        for method in METHOD_ORDER:
            sub = rho_sub[rho_sub["method"] == method]
            if sub.empty:
                continue
            x = sub["N"].map(x_lookup).to_numpy(dtype=float)
            mean = sub["mean_runtime"].to_numpy(dtype=float)
            lower = sub["q25_runtime"].to_numpy(dtype=float)
            upper = sub["q75_runtime"].to_numpy(dtype=float)
            color = PALETTE[method]

            ax.fill_between(x, lower, upper, color=color, alpha=0.10, linewidth=0)
            ax.plot(
                x,
                mean,
                color=color,
                linewidth=1.55,
                marker=METHOD_MARKERS[method],
                markersize=4.8,
                markerfacecolor="white",
                markeredgewidth=1.0,
                label=method,
            )

        ax.set_title(r"$\rho={:.1f}$".format(rho), fontsize=7.3, pad=3)
        ax.set_yscale("log")
        ax.set_xlim(-0.18, len(x_ticks) - 0.82)
        ax.set_xticks(range(len(x_ticks)))
        ax.set_xticklabels([f"{int(v):,}" for v in x_ticks], rotation=28, ha="right")
        ax.set_xlabel("Sample size $N$")
        ax.set_ylim(ymin, ymax)
        ax.grid(True, axis="y", which="major", color=PALETTE["grid"], linewidth=0.6, alpha=0.75)
        ax.grid(False, axis="x")
        ax.tick_params(axis="both", which="major", length=3, width=0.7)
        ax.minorticks_off()

    axes[0].set_ylabel("Runtime (s)")
    method_handles = [
        Line2D(
            [0],
            [0],
            color=PALETTE[method],
            linewidth=1.55,
            marker=METHOD_MARKERS[method],
            markersize=4.8,
            markerfacecolor="white",
            markeredgewidth=1.0,
            label=method,
        )
        for method in METHOD_ORDER
    ]
    band_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=1.8,
            marker="o",
            markersize=5.2,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label="Line: mean",
        ),
        Patch(facecolor="#777777", edgecolor="none", alpha=0.12, label="Band: IQR"),
    ]
    legend_handles = method_handles + band_handles
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.12, 0.035, 0.76, 0.045),
        mode="expand",
        ncol=len(legend_handles),
        fontsize=5.8,
        handlelength=1.6,
        handletextpad=0.5,
        labelspacing=0.35,
        columnspacing=0.8,
        borderaxespad=0.0,
    )

    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_base}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot runtime over N and rho.")
    parser.add_argument(
        "--csv",
        default="../remote_results/ssh_baichuan_mo_20260625/outputs/synthetic/synthetic_results.csv",
        help="Synthetic result CSV.",
    )
    parser.add_argument(
        "--out-base",
        default="../Sparse_DCM_IJOC/Figures/sparse_dcm_runtime_vs_N_rho",
        help="Output path without extension.",
    )
    return parser.parse_args()


def run(args):
    df, agg = load_summary(args.csv)
    plot_runtime_grid(df, agg, args.out_base)
    print(f"figure -> {args.out_base}.(svg|pdf|tiff|png)")


if __name__ == "__main__":
    run(parse_args())
