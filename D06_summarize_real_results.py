"""Summarize real-data experiment results for the manuscript."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


METHOD_ORDER = ["MNL", "L1-Lasso", "Sparse-DCM"]
DATASET_LABELS = {
    "swissmetro": "Swissmetro",
    "london_lpmc": "London LPMC",
    "nhts_trip_purpose": "NHTS trip purpose",
    "catsup": "Catsup",
    "cracker": "Cracker",
    "electricity": "Electricity",
    "margarine": "Margarine",
    "heating": "Heating",
    "fishing": "Fishing",
    "hc": "Heating/cooling",
    "japanese_fdi_country": "Japanese FDI",
    "camera": "Camera",
    "bank": "Bank",
    "orange_juice": "Orange juice",
    "tuna": "Tuna",
}


def method_key(method):
    return (METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER), method)


def fmt_mean_std(values, digits=3):
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if arr.size == 0:
        return "NA"
    if arr.size == 1:
        return f"{arr.mean():.{digits}f}"
    return f"{arr.mean():.{digits}f} ($\\pm${arr.std(ddof=1):.{digits}f})"


def dataframe_to_latex(table):
    alignment = "l" * len(table.columns)
    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(table.columns) + r" \\",
        r"\midrule",
    ]
    previous_dataset = None
    for _, row in table.iterrows():
        dataset = row["Dataset"]
        if previous_dataset is not None and dataset != previous_dataset:
            lines.append(r"\noalign{\vskip 1pt}\hline\noalign{\vskip 1pt}")
        lines.append(" & ".join(str(row[col]) for col in table.columns) + r" \\")
        previous_dataset = dataset
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def summarize(df):
    df = df.copy()
    df["val_ll_per_obs"] = df["val_log_likelihood"] / df["n_val"]
    df["train_ll_per_obs"] = df["train_log_likelihood"] / df["n_train"]

    rows = []
    for dataset in sorted(df["dataset"].unique()):
        dsub = df[df["dataset"] == dataset]
        methods = sorted(dsub["method"].unique(), key=method_key)

        for method in methods:
            sub = dsub[dsub["method"] == method]
            test_ll = fmt_mean_std(sub["test_log_likelihood"], 1)
            test_acc = fmt_mean_std(sub["test_accuracy"], 3)
            rows.append({
                "Dataset": DATASET_LABELS.get(dataset, dataset),
                "Method": method,
                "Test LL": test_ll,
                "Test acc": test_acc,
                "Selected size": fmt_mean_std(sub["selected_support_size"], 1),
                "Runtime (s)": fmt_mean_std(sub["runtime_sec"], 1),
            })
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize real-data experiment results.")
    parser.add_argument("--results", default="../outputs/real/real_results.csv")
    parser.add_argument("--out-dir", default="../outputs/real/tables")
    return parser.parse_args()


def run(args):
    df = pd.read_csv(args.results)
    table = summarize(df)
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "real_summary_by_dataset_method.csv")
    tex_path = os.path.join(args.out_dir, "real_summary_by_dataset_method.tex")
    table.to_csv(csv_path, index=False)
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(dataframe_to_latex(table))
    print(f"table -> {csv_path}")
    print(f"table -> {tex_path}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    run(parse_args())
