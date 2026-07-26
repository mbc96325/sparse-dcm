import pandas as pd

from C00_cv_utils import (
    RESULT_DIR,
    SPLIT_DIR,
    TRUE_M_LIST,
    beta_df_to_vector,
    build_feature_tensor,
    ensure_cv_dirs,
    evaluate_predictions,
    load_model_spec,
    load_true_beta,
)


if __name__ == "__main__":
    ensure_cv_dirs()
    model_spec = load_model_spec()
    records = []

    for true_m in TRUE_M_LIST:
        beta_df = load_true_beta(true_m)

        for split_id in range(5):
            train_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_train_split_{split_id}.csv")
            val_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_validation_split_{split_id}.csv")
            test_df = pd.read_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_test_split_{split_id}.csv")

            param_names = build_feature_tensor(train_df, model_spec)[2]
            beta_vector = beta_df_to_vector(beta_df, param_names)

            train_metrics = evaluate_predictions(train_df, model_spec, param_names, beta_vector)
            val_metrics = evaluate_predictions(val_df, model_spec, param_names, beta_vector)
            test_metrics = evaluate_predictions(test_df, model_spec, param_names, beta_vector)

            records.append({
                "true_m": true_m,
                "split": split_id,
                "model": "Oracle",
                "selected_parameter": "True support",
                "train_accuracy": train_metrics["accuracy"],
                "train_log_likelihood": train_metrics["log_likelihood"],
                "val_accuracy": val_metrics["accuracy"],
                "val_log_likelihood": val_metrics["log_likelihood"],
                "test_accuracy": test_metrics["accuracy"],
                "test_log_likelihood": test_metrics["log_likelihood"],
                "compute_time": 0.0,
                "selected_count": int((beta_vector != 0).sum()),
                "complexity": int((beta_vector != 0).sum()),
            })

    results_df = pd.DataFrame(records)
    output_path = f"{RESULT_DIR}/C05_oracle_cv_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"Saved Oracle CV results to {output_path}")
