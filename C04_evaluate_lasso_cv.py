import time

import numpy as np
import pandas as pd

from B01_lasso_baseline import (
    build_feature_tensor,
    get_active_indices,
    solve_mnl_lasso,
)
from C00_cv_utils import (
    LASSO_LAMBDA_CANDIDATES,
    RESULT_DIR,
    SPLIT_DIR,
    TRUE_M_LIST,
    choose_best_hyperparameter,
    ensure_cv_dirs,
    evaluate_predictions,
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
            X_train, Y_train, param_names = build_feature_tensor(train_df, model_spec)
            total_params = len(param_names)

            candidate_rows = []
            for lmbda in LASSO_LAMBDA_CANDIDATES:
                print(f"Evaluating L1-Lasso: true_M={true_m}, split={split_id}, lambda={lmbda}")
                start_time = time.time()
                beta_full = solve_mnl_lasso(X_train, Y_train, lmbda, initial_beta=np.zeros(total_params))
                compute_time = time.time() - start_time
                active_indices = get_active_indices(beta_full)

                train_metrics = evaluate_predictions(train_df, model_spec, param_names, beta_full)
                val_metrics = evaluate_predictions(val_df, model_spec, param_names, beta_full)
                test_metrics = evaluate_predictions(test_df, model_spec, param_names, beta_full)

                candidate_rows.append({
                    "true_m": true_m,
                    "split": split_id,
                    "model": "L1-Lasso",
                    "selected_parameter": f"lambda = {lmbda}",
                    "train_accuracy": train_metrics["accuracy"],
                    "train_log_likelihood": train_metrics["log_likelihood"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_log_likelihood": val_metrics["log_likelihood"],
                    "test_accuracy": test_metrics["accuracy"],
                    "test_log_likelihood": test_metrics["log_likelihood"],
                    "compute_time": compute_time,
                    "selected_count": len(active_indices),
                    "complexity": len(active_indices),
                })

            best_row = choose_best_hyperparameter(candidate_rows)
            records.append(best_row)

    results_df = pd.DataFrame(records)
    output_path = f"{RESULT_DIR}/C04_lasso_cv_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"Saved L1/post-Lasso CV results to {output_path}")
