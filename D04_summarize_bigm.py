"""Build the manuscript Big-M benchmark table from raw result CSVs.

The Big-M experiment is intentionally separate from the main synthetic grid.
This script records the exact balanced subset used in the paper table:

* N=500 expanded benchmark: K in {25, 50, 100} with
  rho in {0, 0.3, 0.6, 0.8}; three seeds for each cell.
* N=1000 benchmark: K in {25, 50, 100}, rho in {0, 0.3, 0.6, 0.8};
  three seeds for each cell.

Rows with Big-M status ``no_solution`` are counted in runtime and status
diagnostics, but Big-M support F1 is reported as NA when no solution is
returned.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd


DEFAULT_EXPANDED = "../remote_results/ssh_baichuan_mo_20260625/outputs/synthetic/bigm_expanded_results_20260626.csv"
DEFAULT_PILOT = "../remote_results/ssh_baichuan_mo_20260625/outputs/synthetic/bigm_results.csv"
DEFAULT_ADDITIONS = "../remote_results/ssh_baichuan_mo_20260625/outputs/synthetic/bigm_table3_additions_20260630.csv"
DEFAULT_RHO0_ADDITIONS = "../remote_results/ssh_baichuan_mo_20260625/outputs/synthetic/bigm_table3_rho0_20260630.csv"


ROW_SPECS = [
    {
        "sample": "$N=500$",
        "label": "$K=25$, $\\rho=0,0.3,0.6,0.8$",
        "N": 500,
        "K": 25,
        "rhos": [0.0, 0.3, 0.6, 0.8],
    },
    {
        "sample": "$N=500$",
        "label": "$K=50$, $\\rho=0,0.3,0.6,0.8$",
        "N": 500,
        "K": 50,
        "rhos": [0.0, 0.3, 0.6, 0.8],
    },
    {
        "sample": "$N=500$",
        "label": "$K=100$, $\\rho=0,0.3,0.6,0.8$",
        "N": 500,
        "K": 100,
        "rhos": [0.0, 0.3, 0.6, 0.8],
    },
    {
        "sample": "$N=1000$",
        "label": "$K=25$, $\\rho=0,0.3,0.6,0.8$",
        "N": 1000,
        "K": 25,
        "rhos": [0.0, 0.3, 0.6, 0.8],
    },
    {
        "sample": "$N=1000$",
        "label": "$K=50$, $\\rho=0,0.3,0.6,0.8$",
        "N": 1000,
        "K": 50,
        "rhos": [0.0, 0.3, 0.6, 0.8],
    },
    {
        "sample": "$N=1000$",
        "label": "$K=100$, $\\rho=0,0.3,0.6,0.8$",
        "N": 1000,
        "K": 100,
        "rhos": [0.0, 0.3, 0.6, 0.8],
    },
]


def load_results(paths):
    frames = []
    for path in paths:
        if path and os.path.exists(path):
            try:
                frame = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                continue
            frame["source_file"] = os.path.basename(path)
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("No Big-M result CSVs were found.")
    df = pd.concat(frames, ignore_index=True)
    df["N"] = df["n_train"] + df["n_val"] + df["n_test"]
    return df


def status_count(bigm, status):
    return int((bigm["status"] == status).sum())


def mean_or_na(series, digits=3):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return "NA"
    return f"{values.mean():.{digits}f}"


def mean_value(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.mean())


def fmt_mean(value, digits):
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def pct_tag(color, arrow, pct):
    return f" {{\\textcolor{{{color}}}{{$\\{arrow}${abs(pct):.1f}\\%}}}}"


def decorate_sparse_f1(sparse_value, bigm_value):
    base = fmt_mean(sparse_value, 3)
    if sparse_value is None or bigm_value is None:
        return base
    pct = (sparse_value - bigm_value) / bigm_value * 100
    if pct >= 0:
        return base + pct_tag("green!50!black", "uparrow", pct)
    return base + pct_tag("red", "downarrow", pct)


def decorate_sparse_runtime(sparse_value, bigm_value):
    base = fmt_mean(sparse_value, 1)
    if sparse_value is None or bigm_value is None:
        return base
    pct = (bigm_value - sparse_value) / bigm_value * 100
    if pct >= 0:
        return base + pct_tag("green!50!black", "downarrow", pct)
    return base + pct_tag("red", "uparrow", pct)


def build_table(df):
    rows = []
    for spec in ROW_SPECS:
        scenarios = df[
            (df["N"] == spec["N"]) &
            (df["num_candidates"] == spec["K"]) &
            (df["feature_correlation"].isin(spec["rhos"]))
        ]

        bigm = scenarios[scenarios["method"] == "BigM-MINLP"]
        sparse = scenarios[scenarios["method"] == "Sparse-DCM"]
        returned_bigm = bigm[bigm["status"] != "no_solution"]
        bigm_f1 = mean_value(returned_bigm["support_f1"])
        sparse_f1 = mean_value(sparse["support_f1"])
        bigm_runtime = mean_value(bigm["runtime_sec"])
        sparse_runtime = mean_value(sparse["runtime_sec"])

        rows.append({
            "Sample": spec["sample"],
            "$K$ and correlations": spec["label"],
            "Scenarios": bigm["scenario_id"].nunique(),
            "Opt./InAcc./No Sol.": (
                f"{status_count(bigm, 'optimal')}/"
                f"{status_count(bigm, 'optimal_inaccurate')}/"
                f"{status_count(bigm, 'no_solution')}"
            ),
            "BigM F1": fmt_mean(bigm_f1, 3),
            "Sparse F1": decorate_sparse_f1(sparse_f1, bigm_f1),
            "BigM runtime": fmt_mean(bigm_runtime, 1),
            "Sparse runtime": decorate_sparse_runtime(sparse_runtime, bigm_runtime),
        })
    return pd.DataFrame(rows)


def save_table(table, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "bigm_benchmark_balanced.csv")
    tex_path = os.path.join(out_dir, "bigm_benchmark_balanced.tex")
    table.to_csv(csv_path, index=False)
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(dataframe_to_latex(table))
    print(f"table -> {csv_path}")
    print(f"table -> {tex_path}")


def dataframe_to_latex(table):
    expected = [
        "Sample", "$K$ and correlations", "Scenarios", "Opt./InAcc./No Sol.",
        "BigM F1", "Sparse F1", "BigM runtime", "Sparse runtime",
    ]
    if list(table.columns) == expected:
        alignment = "cccccccc"
        header_lines = [
            r"\multicolumn{1}{c}{\multirow{2}{*}{Sample}} & "
            r"\multicolumn{1}{c}{\multirow{2}{*}{$K$ and correlations}} & "
            r"\multicolumn{1}{c}{\multirow{2}{*}{Scenarios}} & "
            r"\multicolumn{1}{c}{\multirow{2}{*}{Opt./InAcc./No Sol.}} & "
            r"\multicolumn{2}{c}{F1} & \multicolumn{2}{c}{Runtime} \\",
            r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r" & & & & Big-$M$ & Sparse-DCM & Big-$M$ & Sparse-DCM \\",
        ]
    else:
        alignment = "l" * len(table.columns)
        header_lines = [" & ".join(table.columns) + r" \\"]
    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        *header_lines,
        r"\midrule",
    ]
    for _, row in table.iterrows():
        lines.append(" & ".join(str(row[col]) for col in table.columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Summarise the balanced Big-M benchmark table.")
    parser.add_argument("--expanded-results", default=DEFAULT_EXPANDED)
    parser.add_argument("--pilot-results", default=DEFAULT_PILOT)
    parser.add_argument("--additional-results", nargs="*", default=[DEFAULT_ADDITIONS, DEFAULT_RHO0_ADDITIONS])
    parser.add_argument("--out-dir", default="../remote_results/ssh_baichuan_mo_20260625/outputs/tables")
    return parser.parse_args()


def run(args):
    df = load_results([args.expanded_results, args.pilot_results, *args.additional_results])
    table = build_table(df)
    save_table(table, args.out_dir)
    print(table.to_string(index=False))


if __name__ == "__main__":
    run(parse_args())
