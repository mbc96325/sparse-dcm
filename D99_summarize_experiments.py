"""Summarise experiment results into manuscript-ready tables and figures.

Consumes one or more result CSVs written in the :mod:`D00_common` schema
(``RESULT_SCHEMA_FIELDS``) and produces, under ``--out-dir``:

Tables (``tables/``), each as ``.csv`` and ``.tex``:
  * ``summary_by_method``        -- mean (+/- std) of the headline metrics per method.
  * ``recovery_by_candidates``   -- support recovery + prediction, grouped by K.
  * ``scalability_by_candidates``-- runtime + solver status, by method and K.
  * ``solver_status_by_method``  -- Sparse-DCM status and optimality-gap diagnostics.
  * ``ablation_by_method``       -- only when ablation-labelled rows are present.

Figures (``figures/``), each as ``.pdf`` and ``.png``:
  * ``support_f1_vs_candidates`` -- support F1 vs K, one line per method (RQ1/RQ2).
  * ``runtime_vs_candidates``    -- mean runtime vs K, log-scaled (RQ2).
  * ``exact_recovery_vs_candidates`` -- exact-recovery rate vs K.
  * ``ablation_*``               -- only when ablation rows are present (RQ3).

The summariser is defensive: it only emits a table/figure when the columns it
needs are populated, so it works on a pilot run, the full grid, or real-data
results without edits.

Usage
-----
    python D99_summarize_experiments.py \
        --results ../outputs/synthetic/synthetic_results.csv \
        --out-dir ../outputs
"""

from __future__ import annotations

import argparse
import os

try:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.9,
        "legend.frameon": False,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
    })
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
import numpy as np
import pandas as pd

from D00_common import RESULT_SCHEMA_FIELDS


# Canonical method display order; unknown methods (e.g. ablation labels) sort after.
METHOD_ORDER = ["Oracle", "MNL", "L1-Lasso", "BigM-MINLP", "Sparse-DCM"]
ABLATION_ORDER = [
    "SDCM (no TR)",
    "SDCM",
]
ABLATION_LABEL_MAP = {
    "SDCM+NoGood": "SDCM (base)",
    "SDCM-Full": "SDCM",
}
# Ablation labels are anything outside the canonical baseline set.
BASELINE_METHODS = set(METHOD_ORDER)
METHOD_COLORS = {
    "Oracle": "#7A7A7A",
    "MNL": "#4C78A8",
    "L1-Lasso": "#F28E2B",
    "BigM-MINLP": "#8E6BBE",
    "Sparse-DCM": "#2F8F5B",
}
METHOD_MARKERS = {
    "Oracle": "o",
    "MNL": "s",
    "L1-Lasso": "^",
    "BigM-MINLP": "D",
    "Sparse-DCM": "o",
}


def method_sort_key(method):
    return (METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER), method)


def ablation_sort_key(method):
    return (ABLATION_ORDER.index(method) if method in ABLATION_ORDER else len(ABLATION_ORDER), method)


def fmt_mean_std(series, digits=3):
    arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    if arr.size == 0:
        return ""
    if arr.size == 1:
        return f"{arr.mean():.{digits}f}"
    return f"{arr.mean():.{digits}f} (±{arr.std(ddof=1):.{digits}f})"


def has_data(df, col):
    return col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any()


def order_methods(df):
    methods = sorted(df["method"].unique(), key=method_sort_key)
    return methods


def save_table(df, out_dir, name, index=False, float_format="%.4f"):
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    csv_path = os.path.join(out_dir, "tables", f"{name}.csv")
    tex_path = os.path.join(out_dir, "tables", f"{name}.tex")
    df.to_csv(csv_path, index=index)
    latex = dataframe_to_latex(df, index=index, float_format=float_format)
    # Make the LaTeX compile under the INFORMS template: the unicode +/- sign
    # must become math-mode \pm.
    latex = latex.replace("±", r"$\pm$")
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(latex)
    print(f"  table -> {csv_path}")
    return csv_path


def dataframe_to_latex(df, index=False, float_format="%.4f"):
    """Small dependency-free LaTeX table writer.

    Recent pandas versions route ``DataFrame.to_latex`` through Styler, which
    requires Jinja2. The experiment environment may not have that optional
    dependency, so we keep table generation self-contained.
    """
    table = df.reset_index() if index else df.copy()

    def format_col(col):
        if isinstance(col, tuple):
            return " ".join(str(part) for part in col if str(part) != "")
        return str(col)

    def format_value(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return float_format % value
        return str(value)

    headers = [format_col(col) for col in table.columns]
    alignment = "l" * len(headers)
    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        lines.append(" & ".join(format_value(row[col]) for col in table.columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def save_figure(fig, out_dir, name):
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        path = os.path.join(out_dir, "figures", f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"  figure -> {os.path.join(out_dir, 'figures', name)}.(pdf|png|svg)")


# ============================================================
# Tables
# ============================================================
def table_summary_by_method(df, out_dir):
    metric_cols = [
        ("support_f1", "Support F1", 3),
        ("support_precision", "Precision", 3),
        ("support_recall", "Recall", 3),
        ("exact_recovery", "Exact recovery", 3),
        ("coef_rmse", "Coef RMSE", 3),
        ("test_log_likelihood", "Test LL", 1),
        ("test_accuracy", "Test acc", 3),
        ("runtime_sec", "Runtime (s)", 2),
    ]
    rows = []
    for method in order_methods(df):
        sub = df[df["method"] == method]
        row = {"Method": method, "Scenarios": sub["scenario_id"].nunique()}
        for col, label, digits in metric_cols:
            if has_data(df, col):
                row[label] = fmt_mean_std(sub[col], digits)
        rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table, out_dir, "summary_by_method")
    return table


def table_grouped_by_candidates(df, out_dir, value_cols, name, agg="mean"):
    """Pivot ``value_cols`` (mean) by num_candidates x method."""
    if not has_data(df, "num_candidates"):
        return None
    available = [c for c in value_cols if has_data(df, c)]
    if not available:
        return None
    frames = []
    methods = order_methods(df)
    for col in available:
        piv = df.pivot_table(index="num_candidates", columns="method", values=col, aggfunc=agg)
        piv = piv.reindex(columns=[m for m in methods if m in piv.columns])
        piv.columns = pd.MultiIndex.from_product([[col], piv.columns])
        frames.append(piv)
    table = pd.concat(frames, axis=1).round(4).reset_index()
    save_table(table, out_dir, name)
    return table


def table_ablation(df, out_dir):
    ablation = df[~df["method"].isin(BASELINE_METHODS)]
    ablation = ablation.copy()
    ablation["method"] = ablation["method"].replace(ABLATION_LABEL_MAP)
    ablation = ablation[ablation["method"].isin(ABLATION_ORDER)]
    if ablation.empty:
        return None
    print("Ablation rows detected -> building ablation table.")
    rows = []
    for method in sorted(ablation["method"].unique(), key=ablation_sort_key):
        sub = ablation[ablation["method"] == method]
        rows.append({
            "Variant": method,
            "Support F1": fmt_mean_std(sub["support_f1"], 3),
            "Exact recovery": fmt_mean_std(sub["exact_recovery"], 3),
            "Test LL": fmt_mean_std(sub["test_log_likelihood"], 1),
            "Runtime (s)": fmt_mean_std(sub["runtime_sec"], 2),
            "Master solves": fmt_mean_std(sub["n_master_solves"], 1) if has_data(df, "n_master_solves") else "",
            "OA cuts": fmt_mean_std(sub["n_oa_cuts"], 1) if has_data(df, "n_oa_cuts") else "",
            "Fixed zero": fmt_mean_std(sub["n_screened_zero"], 1) if has_data(df, "n_screened_zero") else "",
            "Fixed one": fmt_mean_std(sub["n_screened_one"], 1) if has_data(df, "n_screened_one") else "",
            "Fractional cuts": fmt_mean_std(sub["n_fractional_cuts"], 1) if has_data(df, "n_fractional_cuts") else "",
            "Bundle certificates": fmt_mean_std(sub["n_bundle_certificates"], 1) if has_data(df, "n_bundle_certificates") else "",
        })
    table = pd.DataFrame(rows)
    save_table(table, out_dir, "ablation_by_method")
    return table


def table_solver_status(df, out_dir):
    """Summarise solver statuses for methods that report OA diagnostics."""
    if not {"method", "status", "scenario_id"}.issubset(df.columns):
        return None
    sparse_like = df["method"].astype(str).str.contains("Sparse-DCM|SDCM", regex=True, na=False)
    diag = df[sparse_like | df["n_oa_cuts"].notna() | df["optimality_gap"].notna()].copy()
    diag = diag[diag["status"].notna()]
    if diag.empty:
        return None

    status_labels = {
        "optimal": "Global gap closed",
        "converged": "Gap closed",
        "max_iter": "Iteration limit",
        "master_failed": "Master failed",
        "inner_failed": "Inner-solve gap failure",
        "ok": "Completed, gap not recorded",
    }

    rows = []
    for (method, status), sub in diag.groupby(["method", "status"], sort=True):
        gap = pd.to_numeric(sub["optimality_gap"], errors="coerce").dropna()
        rows.append({
            "Method": method,
            "Status": status_labels.get(status, status),
            "Scenarios": sub["scenario_id"].nunique(),
            "Support F1": sub["support_f1"].mean(),
            "Exact recovery": sub["exact_recovery"].mean(),
            "Runtime (s)": sub["runtime_sec"].mean(),
            "Mean gap": gap.mean() if not gap.empty else np.nan,
            "Median gap": gap.median() if not gap.empty else np.nan,
        })
    table = pd.DataFrame(rows).round({
        "Support F1": 3,
        "Exact recovery": 3,
        "Runtime (s)": 2,
        "Mean gap": 4,
        "Median gap": 4,
    })
    save_table(table, out_dir, "solver_status_by_method")
    return table


# ============================================================
# Figures
# ============================================================
def _line_vs_candidates(df, value_col, ylabel, title, out_dir, name, logy=False,
                        direct_labels=False):
    if plt is None:
        print(f"  figure skipped ({name}): matplotlib is not available.")
        return
    if not (has_data(df, "num_candidates") and has_data(df, value_col)):
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    plotted = []
    for method in order_methods(df):
        sub = df[df["method"] == method]
        grp = sub.groupby("num_candidates")[value_col].mean().sort_index()
        if grp.empty:
            continue
        ax.plot(
            grp.index,
            grp.values,
            marker=METHOD_MARKERS.get(method, "o"),
            linewidth=2.1,
            markersize=6.5,
            label=method,
            color=METHOD_COLORS.get(method),
            markeredgewidth=0,
        )
        plotted.append((method, grp))
    ax.set_xlabel("Number of candidate coefficients $K$", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    if title:
        ax.set_title(title, fontsize=14)
    if logy:
        ax.set_yscale("log")
    if direct_labels and plotted:
        xmax = max(float(grp.index.max()) for _, grp in plotted)
        ax.set_xlim(right=xmax * 1.22)
        for method, grp in plotted:
            ax.text(
                float(grp.index.max()) * 1.035,
                float(grp.iloc[-1]),
                method,
                color=METHOD_COLORS.get(method, "#333333"),
                va="center",
                ha="left",
                fontsize=11,
                clip_on=False,
            )
    ax.tick_params(axis="both", labelsize=11, width=0.9)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_linewidth(0.9)
    ax.grid(True, which="major", axis="y", alpha=0.22, linewidth=0.7)
    ax.grid(True, which="major", axis="x", alpha=0.10, linewidth=0.6)
    if not direct_labels:
        ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    save_figure(fig, out_dir, name)


def figure_support_f1(df, out_dir):
    _line_vs_candidates(df, "support_f1", "Mean support F1",
                        "Support recovery vs. number of candidates", out_dir,
                        "support_f1_vs_candidates")


def figure_runtime(df, out_dir):
    _line_vs_candidates(df, "runtime_sec", "Mean runtime (s)",
                        "", out_dir,
                        "runtime_vs_candidates", logy=True, direct_labels=True)


def figure_exact_recovery(df, out_dir):
    _line_vs_candidates(df, "exact_recovery", "Exact-recovery rate",
                        "Exact recovery vs. number of candidates", out_dir,
                        "exact_recovery_vs_candidates")


def figure_ablation(df, out_dir):
    if plt is None:
        print("  figure skipped (ablation_support_f1): matplotlib is not available.")
        return
    ablation = df[~df["method"].isin(BASELINE_METHODS)]
    ablation = ablation.copy()
    ablation["method"] = ablation["method"].replace(ABLATION_LABEL_MAP)
    ablation = ablation[ablation["method"].isin(ABLATION_ORDER)]
    if ablation.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    variants = sorted(ablation["method"].unique(), key=ablation_sort_key)
    f1 = [ablation[ablation["method"] == v]["support_f1"].mean() for v in variants]
    ax.bar(range(len(variants)), f1)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean support F1")
    ax.set_title("Ablation: algorithmic-component contribution")
    ax.grid(True, axis="y", alpha=0.3)
    save_figure(fig, out_dir, "ablation_support_f1")


# ============================================================
# Driver
# ============================================================
def load_results(paths):
    frames = []
    for path in paths:
        if not os.path.exists(path):
            print(f"  WARNING: results file not found, skipping: {path}")
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError("No result files could be read.")
    df = pd.concat(frames, ignore_index=True)
    missing = [c for c in RESULT_SCHEMA_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Result files are missing schema columns: {missing}")
    return df


def run(args):
    df = load_results(args.results)
    print(f"Loaded {len(df)} rows | {df['scenario_id'].nunique()} scenarios | "
          f"methods: {sorted(df['method'].unique())}")

    print("\nTables:")
    table_summary_by_method(df, args.out_dir)
    table_grouped_by_candidates(
        df, args.out_dir,
        ["support_f1", "exact_recovery", "test_log_likelihood", "test_accuracy"],
        "recovery_by_candidates",
    )
    table_grouped_by_candidates(
        df, args.out_dir, ["runtime_sec", "timeout"], "scalability_by_candidates",
    )
    table_solver_status(df, args.out_dir)
    table_ablation(df, args.out_dir)

    print("\nFigures:")
    figure_support_f1(df, args.out_dir)
    figure_runtime(df, args.out_dir)
    figure_exact_recovery(df, args.out_dir)
    figure_ablation(df, args.out_dir)

    print(f"\nDone. Artifacts under {args.out_dir}/tables and {args.out_dir}/figures.")


def parse_args():
    p = argparse.ArgumentParser(description="Summarise experiment results into tables and figures.")
    p.add_argument("--results", nargs="+",
                   default=["../outputs/synthetic/synthetic_results.csv"],
                   help="One or more result CSVs in the D00_common schema.")
    p.add_argument("--out-dir", default="../outputs",
                   help="Root output dir; tables/ and figures/ are created within.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
