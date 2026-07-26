import os
import pickle as pkl

import numpy as np
import pandas as pd
from scipy.optimize import minimize


TRUE_M_LIST = [3, 5, 7, 9, 11]
SPARSE_DCM_CANDIDATES = [3, 5, 7, 9, 11, 13]
LASSO_LAMBDA_CANDIDATES = [0, 1, 10, 100, 500, 1000, 2000]

CV_OUTPUT_DIR = "cv_outputs"
SPLIT_DIR = os.path.join(CV_OUTPUT_DIR, "synthetic_splits")
RESULT_DIR = os.path.join(CV_OUTPUT_DIR, "results")
TABLE_DIR = os.path.join(CV_OUTPUT_DIR, "tables")


def ensure_cv_dirs():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(TABLE_DIR, exist_ok=True)


def load_model_spec():
    return pkl.load(open("swiss_data/Model_specification.pkl", "rb"))


def load_synthetic_data(true_m):
    return pd.read_csv(f"swiss_data/swissmetro_synthetic_sample_sparse_support_{true_m}.csv")


def load_true_beta(true_m):
    return pd.read_csv(f"swiss_data/beta_sparse_support_{true_m}.csv")


def build_feature_tensor(df, model_spec):
    N = len(df)
    modes = ['TRAIN', 'SM', 'CAR']
    social_vars = model_spec.get('SocialDemo', [])

    Y = np.zeros((N, len(modes)))
    Y[np.arange(N), df['CHOICE'].values - 1] = 1

    X = {}
    param_names_ordered = []
    for j, mode in enumerate(modes):
        cols = []
        if mode != 'TRAIN':
            cols.append(np.ones(N))
            param_names_ordered.append(f"ASC_{mode}")
        for feature in model_spec.get(mode, []):
            cols.append(df[feature].values)
            param_names_ordered.append(f"B_{feature}_{mode}")
        if mode != 'TRAIN':
            for s_var in social_vars:
                cols.append(df[s_var].values)
                param_names_ordered.append(f"B_{s_var}_{mode}")
        X[j] = np.column_stack(cols)

    return X, Y, param_names_ordered


def evaluate_mnl(beta, X):
    J = len(X)
    N = X[0].shape[0]
    V = np.zeros((N, J))

    offset = 0
    for j in range(J):
        Kj = X[j].shape[1]
        V[:, j] = X[j] @ beta[offset: offset + Kj]
        offset += Kj

    maxV = np.max(V, axis=1, keepdims=True)
    expV = np.exp(V - maxV)
    sumExpV = np.sum(expV, axis=1, keepdims=True)
    P = expV / sumExpV
    logsum = (maxV + np.log(sumExpV)).flatten()
    return P, V, logsum


def negative_log_likelihood(beta, X, Y):
    _, V, logsum = evaluate_mnl(beta, X)
    return np.sum(logsum - np.sum(Y * V, axis=1))


def negative_log_likelihood_ridge(beta, X, Y, gamma):
    return negative_log_likelihood(beta, X, Y) + gamma * np.sum(beta ** 2)


def fit_full_mnl(df, model_spec, gamma=0.0):
    X, Y, param_names = build_feature_tensor(df, model_spec)
    initial_beta = np.zeros(len(param_names))

    objective = negative_log_likelihood if gamma == 0 else negative_log_likelihood_ridge
    args = (X, Y) if gamma == 0 else (X, Y, gamma)

    res = minimize(
        objective,
        initial_beta,
        args=args,
        method="L-BFGS-B",
        tol=1e-10,
        options={"maxiter": 500}
    )

    return param_names, res.x


def evaluate_predictions(df, model_spec, param_names, beta_vector):
    X, Y, param_names_eval = build_feature_tensor(df, model_spec)
    if list(param_names_eval) != list(param_names):
        raise ValueError("Parameter ordering mismatch during prediction.")

    P, _, _ = evaluate_mnl(beta_vector, X)
    predicted_choice = np.argmax(P, axis=1) + 1
    actual_choice = df["CHOICE"].values
    accuracy = float(np.mean(predicted_choice == actual_choice))
    row_idx = np.arange(len(df))
    chosen_prob = P[row_idx, actual_choice - 1]
    log_likelihood = float(np.sum(np.log(chosen_prob + 1e-12)))

    return {
        "accuracy": accuracy,
        "log_likelihood": log_likelihood,
        "num_obs": len(df),
    }


def build_full_beta_from_active(param_names, support_vector, beta_values_active):
    beta_full = np.zeros(len(param_names))
    active_indices = np.where(np.array(support_vector) == 1)[0]
    for idx, value in zip(active_indices, beta_values_active):
        beta_full[idx] = value
    return beta_full


def beta_df_to_vector(beta_df, param_names):
    beta_map = dict(zip(beta_df["beta_names"], beta_df["beta_values"]))
    return np.array([beta_map.get(name, 0.0) for name in param_names], dtype=float)


def choose_best_hyperparameter(candidate_records):
    ranked = sorted(
        candidate_records,
        key=lambda row: (
            row["val_accuracy"],
            row["val_log_likelihood"],
            -row.get("complexity", 0),
        ),
        reverse=True,
    )
    return ranked[0]


def format_mean_std(values, digits=3):
    arr = np.array(values, dtype=float)
    if len(arr) == 1:
        return f"{arr.mean():.{digits}f} (±{0:.{digits}f})"
    return f"{arr.mean():.{digits}f} (±{arr.std(ddof=1):.{digits}f})"


def summarize_results(df_results):
    summary_rows = []
    grouped = df_results.groupby(["true_m", "model"], sort=False)
    model_order = {"Oracle": 0, "MNL": 1, "Sparse-DCM": 2, "L1-Lasso": 3}

    for (true_m, model_name), group in grouped:
        best_params = sorted(group["selected_parameter"].tolist())
        summary_rows.append({
            "True support": true_m,
            "Model": model_name,
            "Best hyperparameters": ", ".join(best_params),
            "Training accuracy": format_mean_std(group["train_accuracy"].values),
            "Training LL": format_mean_std(group["train_log_likelihood"].values, digits=1),
            "Validation accuracy": format_mean_std(group["val_accuracy"].values),
            "Validation LL": format_mean_std(group["val_log_likelihood"].values, digits=1),
            "Testing accuracy": format_mean_std(group["test_accuracy"].values),
            "Testing LL": format_mean_std(group["test_log_likelihood"].values, digits=1),
            "mean_test_accuracy": group["test_accuracy"].mean(),
            "mean_test_log_likelihood": group["test_log_likelihood"].mean(),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df["model_order"] = summary_df["Model"].map(model_order).fillna(999)
    summary_df = summary_df.sort_values(["True support", "model_order", "Model"]).drop(columns=["model_order"])
    return summary_df


def to_latex_table(summary_df):
    latex_df = summary_df[[
        "True support",
        "Model",
        "Best hyperparameters",
        "Training accuracy",
        "Training LL",
        "Validation accuracy",
        "Validation LL",
        "Testing accuracy",
        "Testing LL",
    ]].copy()
    return latex_df.to_latex(index=False, escape=False)
