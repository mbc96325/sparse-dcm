import time

import pandas as pd

from C00_cv_utils import (
    RESULT_DIR,
    SPLIT_DIR,
    TRUE_M_LIST,
    ensure_cv_dirs,
    evaluate_predictions,
    fit_full_mnl,
    load_model_spec,
)


if __name__ == "__main__":
    ensure_cv_dirs()
    model_spec = load_model_spec()
    records = []

    for true_m in TRUE_M_LIST:
        for split_id in range(5):
            train_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_train_split_{split_id}.csv")
            val_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_validation_split_{split_id}.csv")
            test_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_test_split_{split_id}.csv")

            print(f"Evaluating MNL: true_M={true_m}, split={split_id}")
            start_time = time.time()
            param_names, beta_full = fit_full_mnl(train_df, model_spec, gamma=0.0)
            compute_time = time.time() - start_time

            train_metrics = evaluate_predictions(train_df, model_spec, param_names, beta_full)
            val_metrics = evaluate_predictions(val_df, model_spec, param_names, beta_full)
            test_metrics = evaluate_predictions(test_df, model_spec, param_names, beta_full)

            records.append({
                "true_m": true_m,
                "split": split_id,
                "model": "MNL",
                "selected_parameter": "-",
                "train_accuracy": train_metrics["accuracy"],
                "train_log_likelihood": train_metrics["log_likelihood"],
                "val_accuracy": val_metrics["accuracy"],
                "val_log_likelihood": val_metrics["log_likelihood"],
                "test_accuracy": test_metrics["accuracy"],
                "test_log_likelihood": test_metrics["log_likelihood"],
                "compute_time": compute_time,
                "selected_count": len(beta_full),
                "complexity": len(beta_full),
            })

    results_df = pd.DataFrame(records)
    output_path = f"{RESULT_DIR}/C03_mnl_cv_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"Saved MNL CV results to {output_path}")
