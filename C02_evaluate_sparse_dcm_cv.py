import time

import numpy as np
import pandas as pd

from B01_lasso_baseline import refit_mnl_on_support
from B02_sparse_DCM_outer_approximation import sparse_dcm_solver
from C00_cv_utils import (
    RESULT_DIR,
    SPARSE_DCM_CANDIDATES,
    SPLIT_DIR,
    TRUE_M_LIST,
    build_feature_tensor,
    choose_best_hyperparameter,
    ensure_cv_dirs,
    evaluate_predictions,
    load_model_spec,
)


if __name__ == "__main__":
    ensure_cv_dirs()
    model_spec = load_model_spec()
    gamma_value = 1.0
    records = []

    for true_m in TRUE_M_LIST:
        for split_id in range(5):
            train_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_train_split_{split_id}.csv")
            val_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_validation_split_{split_id}.csv")
            test_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_test_split_{split_id}.csv")

            candidate_rows = []
            for candidate_m in SPARSE_DCM_CANDIDATES:
                print(f"Evaluating Sparse-DCM: true_M={true_m}, split={split_id}, candidate_M={candidate_m}")
                start_time = time.time()
                s_opt, beta_values_active, _, param_names = sparse_dcm_solver(
                    train_df, model_spec, candidate_m, greedy_start=False, rand_seed=split_id + 1,
                    gamma=gamma_value, max_iter=100
                )
                support_indices = np.where(np.array(s_opt) == 1)[0]

                # Refit coefficients on the selected support without ridge regularization
                # so evaluation uses the same post-selection estimation style as the benchmarks.
                X_train, Y_train, _ = build_feature_tensor(train_df, model_spec)
                beta_full, refit_time = refit_mnl_on_support(
                    X_train, Y_train, support_indices, np.zeros(len(param_names)), len(param_names)
                )
                compute_time = time.time() - start_time

                train_metrics = evaluate_predictions(train_df, model_spec, param_names, beta_full)
                val_metrics = evaluate_predictions(val_df, model_spec, param_names, beta_full)
                test_metrics = evaluate_predictions(test_df, model_spec, param_names, beta_full)

                candidate_rows.append({
                    "true_m": true_m,
                    "split": split_id,
                    "model": "Sparse-DCM",
                    "selected_parameter": f"M = {candidate_m}",
                    "train_accuracy": train_metrics["accuracy"],
                    "train_log_likelihood": train_metrics["log_likelihood"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_log_likelihood": val_metrics["log_likelihood"],
                    "test_accuracy": test_metrics["accuracy"],
                    "test_log_likelihood": test_metrics["log_likelihood"],
                    "compute_time": compute_time,
                    "refit_time": refit_time,
                    "selected_count": int(np.sum(s_opt)),
                    "complexity": candidate_m,
                })

            best_row = choose_best_hyperparameter(candidate_rows)
            records.append(best_row)

    results_df = pd.DataFrame(records)
    output_path = f"{RESULT_DIR}/C02_sparse_dcm_cv_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"Saved Sparse-DCM CV results to {output_path}")
