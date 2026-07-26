"""Nature-style plot for the primal-gradient speedup benchmark.

This script reads the timing CSV produced by ``D03_gradient_benchmark.py`` and
replots the manuscript Figure 2 without rerunning the benchmark. When the CSV
contains multiple values of K and rho, the figure uses one panel per rho and
one curve per K.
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
    "line": "#0F4D92",
    "band": "#B4C0E4",
    "point": "#484878",
    "text": "#272727",
    "axis": "#4D4D4D",
    "grid": "#D8D8D8",
}

K_COLORS = {
    50: "#0F4D92",
    100: "#7B4EA3",
    250: "#B45F06",
    500: "#146C43",
}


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


def load_summary(csv_path):
    df = pd.read_csv(csv_path)
    required = {"N", "seed", "speedup", "grad_rel_diff"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if "K" not in df.columns:
        df["K"] = 50
    if "rho" not in df.columns:
        df["rho"] = 0.3

    agg = (
        df.groupby(["rho", "K", "N"], as_index=False)
        .agg(
            mean_speedup=("speedup", "mean"),
            min_speedup=("speedup", "min"),
            max_speedup=("speedup", "max"),
            max_rel_diff=("grad_rel_diff", "max"),
            runs=("speedup", "size"),
        )
        .sort_values(["rho", "K", "N"])
    )
    return df, agg


def plot_gradient_speedup(df, agg, out_base):
    apply_publication_style()

    rho_values = sorted(agg["rho"].unique())
    K_values = sorted(agg["K"].unique())
    ncols = len(rho_values)
    fig_width = max(3.5, 2.05 * ncols)
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(fig_width, 2.55),
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.065, right=0.995, top=0.88, bottom=0.30, wspace=0.12)
    axes = np.atleast_1d(axes)
    global_upper = agg["max_speedup"].max()

    for ax, rho in zip(axes, rho_values):
        rho_sub = agg[agg["rho"] == rho]
        x_ticks = sorted(rho_sub["N"].unique())
        x_lookup = {value: idx for idx, value in enumerate(x_ticks)}
        for K in K_values:
            sub = rho_sub[rho_sub["K"] == K]
            if sub.empty:
                continue
            x = sub["N"].map(x_lookup).to_numpy(dtype=float)
            mean = sub["mean_speedup"].to_numpy(dtype=float)
            lower = sub["min_speedup"].to_numpy(dtype=float)
            upper = sub["max_speedup"].to_numpy(dtype=float)
            color = K_COLORS.get(int(K), PALETTE["line"])

            ax.fill_between(
                x,
                lower,
                upper,
                color=color,
                alpha=0.12,
                linewidth=0,
                zorder=1,
            )
            ax.plot(
                x,
                mean,
                color=color,
                linewidth=1.55,
                marker="o",
                markersize=4.8,
                markerfacecolor="white",
                markeredgewidth=1.0,
                label=f"$K={int(K)}$",
                zorder=3,
            )

        ax.set_title(r"$\rho={:.1f}$".format(rho), fontsize=7.3, pad=3)
        ax.set_xlim(-0.18, len(x_ticks) - 0.82)
        ax.set_xticks(range(len(x_ticks)))
        ax.set_xticklabels([f"{int(v):,}" for v in x_ticks], rotation=28, ha="right")
        ax.set_xlabel("Sample size $N$")
        ax.set_ylim(0, global_upper * 1.16)
        ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.6, alpha=0.75)
        ax.grid(False, axis="x")
        ax.tick_params(axis="both", which="major", length=3, width=0.7)
        ax.minorticks_off()

    axes[0].set_ylabel("Speedup over dual gradient")

    legend_handles = [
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
        Patch(
            facecolor="#777777",
            edgecolor="none",
            alpha=0.12,
            label="Band: min-max",
        )
    ]
    k_handles = [
        Line2D(
            [0],
            [0],
            color=K_COLORS.get(int(K), PALETTE["line"]),
            linewidth=1.55,
            marker="o",
            markersize=4.8,
            markerfacecolor="white",
            markeredgewidth=1.0,
            label=f"$K={int(K)}$",
        )
        for K in K_values
    ]
    fig.legend(
        handles=k_handles + legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.10, 0.035, 0.80, 0.045),
        mode="expand",
        ncol=len(k_handles) + len(legend_handles),
        fontsize=5.9,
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
    parser = argparse.ArgumentParser(description="Plot Nature-style gradient speedup figure.")
    parser.add_argument(
        "--csv",
        default="../remote_results/ssh_baichuan_mo_20260625/outputs/tables/gradient_benchmark.csv",
        help="Gradient benchmark timing CSV.",
    )
    parser.add_argument(
        "--out-base",
        default="../Sparse_DCM_IJOC/Figures/sparse_dcm_gradient_speedup_vs_N",
        help="Output path without extension.",
    )
    return parser.parse_args()


def run(args):
    df, agg = load_summary(args.csv)
    plot_gradient_speedup(df, agg, args.out_base)
    print(f"figure -> {args.out_base}.(svg|pdf|tiff|png)")


if __name__ == "__main__":
    run(parse_args())
