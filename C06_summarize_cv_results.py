import os

import pandas as pd

from C00_cv_utils import RESULT_DIR, TABLE_DIR, ensure_cv_dirs, summarize_results, to_latex_table


if __name__ == "__main__":
    ensure_cv_dirs()

    result_files = [
        f"{RESULT_DIR}/C05_oracle_cv_results.csv",
        f"{RESULT_DIR}/C03_mnl_cv_results.csv",
        f"{RESULT_DIR}/C02_sparse_dcm_cv_results.csv",
        f"{RESULT_DIR}/C04_lasso_cv_results.csv",
    ]

    missing_files = [path for path in result_files if not os.path.exists(path)]
    if missing_files:
        raise FileNotFoundError(
            "Missing CV result files. Please run C02-C04 first:\n" + "\n".join(missing_files)
        )

    all_results = pd.concat([pd.read_csv(path) for path in result_files], ignore_index=True)
    all_results.to_csv(f"{TABLE_DIR}/cv_all_fold_results.csv", index=False)

    summary_df = summarize_results(all_results)
    summary_df.to_csv(f"{TABLE_DIR}/cv_summary_table.csv", index=False)

    latex_table = to_latex_table(summary_df)
    with open(f"{TABLE_DIR}/cv_summary_table.tex", "w", encoding="utf-8") as file:
        file.write(latex_table)

    print(summary_df[[
        "True support",
        "Model",
        "Best hyperparameters",
        "Training accuracy",
        "Training LL",
        "Validation accuracy",
        "Validation LL",
        "Testing accuracy",
        "Testing LL",
    ]].to_string(index=False))
    print(f"\nSaved summary table to {TABLE_DIR}")
