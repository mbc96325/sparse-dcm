import os
import time
import pickle as pkl

import numpy as np
import pandas as pd
from scipy.optimize import minimize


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


def negative_log_likelihood_grad(beta, X, Y):
    P, _, _ = evaluate_mnl(beta, X)
    resid = P - Y
    grad_parts = []
    for j in range(len(X)):
        if X[j].shape[1] == 0:
            continue
        grad_parts.append(X[j].T @ resid[:, j])
    if not grad_parts:
        return np.array([])
    return np.concatenate(grad_parts)


def negative_log_likelihood_lasso(beta, X, Y, lmbda):
    return negative_log_likelihood(beta, X, Y) + lmbda * np.sum(np.abs(beta))


def solve_mnl_lasso(X, Y, lmbda, initial_beta):
    res = minimize(
        negative_log_likelihood_lasso,
        initial_beta,
        args=(X, Y, lmbda),
        method="L-BFGS-B",
        tol=1e-8,
        options={"maxiter": 500}
    )
    return res.x


def refit_mnl_on_support(X, Y, active_indices, lasso_betas, total_params):
    if len(active_indices) == 0:
        return np.zeros(total_params), 0.0

    X_reduced = []
    cursor = 0
    for j in range(len(X)):
        Kj = X[j].shape[1]
        local_active = [k for k in range(Kj) if (cursor + k) in active_indices]
        X_reduced.append(X[j][:, local_active] if local_active else np.zeros((X[j].shape[0], 0)))
        cursor += Kj

    initial_values = lasso_betas[active_indices]
    start_time = time.time()
    res = minimize(
        negative_log_likelihood,
        initial_values,
        args=(X_reduced, Y),
        jac=negative_log_likelihood_grad,
        method="L-BFGS-B",
        tol=1e-10,
        options={"maxiter": 500}
    )

    final_betas = np.zeros(total_params)
    final_betas[active_indices] = res.x
    return final_betas, time.time() - start_time


def get_active_indices(beta, threshold=1e-5):
    return np.where(np.abs(beta) > threshold)[0]


def evaluate_lambda(X, Y, lmbda, total_params, threshold=1e-5, initial_beta=None):
    initial_guess = np.zeros(total_params) if initial_beta is None else initial_beta.copy()
    beta = solve_mnl_lasso(X, Y, lmbda, initial_guess)
    active_indices = get_active_indices(beta, threshold=threshold)
    support_size = len(active_indices)
    print(f"Lambda={lmbda:.8f}, Support size={support_size}")
    return {
        "lambda": lmbda,
        "beta": beta,
        "active_indices": active_indices,
        "support_size": support_size,
    }


def search_nearby_lambdas(X, Y, center_lambda, step_lambda, target_m, total_params, threshold, visited):
    jump_multipliers = [1.0, 2.0, 4.0, 8.0]
    jump_signs = [-1.0, 1.0]

    def cached_eval(lmbda, initial_beta=None):
        key = round(float(lmbda), 12)
        if key not in visited:
            visited[key] = evaluate_lambda(
                X, Y, lmbda, total_params, threshold=threshold, initial_beta=initial_beta
            )
        return visited[key]

    best_candidate = None
    best_distance = np.inf

    for multiplier in jump_multipliers:
        for sign in jump_signs:
            candidate_lambda = max(1e-8, center_lambda + sign * multiplier * step_lambda)
            candidate_eval = cached_eval(candidate_lambda, initial_beta=None)
            support_distance = abs(candidate_eval["support_size"] - target_m)

            if candidate_eval["support_size"] == target_m:
                return candidate_eval, visited

            if support_distance < best_distance:
                best_distance = support_distance
                best_candidate = candidate_eval

    return best_candidate, visited


def grid_search_lasso_exact_support(X, Y, target_m, total_params, threshold=1e-5):
    search_start = time.time()
    visited = {}

    def cached_eval(lmbda, initial_beta=None):
        key = round(float(lmbda), 12)
        if key not in visited:
            visited[key] = evaluate_lambda(
                X, Y, lmbda, total_params, threshold=threshold, initial_beta=initial_beta
            )
        return visited[key]

    low_eval = cached_eval(0.0)
    if low_eval["support_size"] == target_m:
        return (
            low_eval["lambda"],
            low_eval["beta"],
            low_eval["active_indices"],
            time.time() - search_start,
            list(visited.values()),
        )

    high_lambda = 1.0
    high_eval = cached_eval(high_lambda, initial_beta=None) # do not use initial beta, otherwise may get stuck
    max_lambda = 1e6

    while high_eval["support_size"] > target_m and high_lambda < max_lambda:
        high_lambda *= 2.0
        high_eval = cached_eval(high_lambda, initial_beta=None)
        if high_eval["support_size"] == target_m:
            return (
                high_eval["lambda"],
                high_eval["beta"],
                high_eval["active_indices"],
                time.time() - search_start,
                list(visited.values()),
            )

    if high_eval["support_size"] > target_m:
        raise RuntimeError(
            f"Binary search could not bracket a lambda with support size <= M={target_m}."
        )

    left_eval = low_eval
    right_eval = high_eval
    best_eval = None
    recent_support_sizes = []
    recent_lambdas = []

    for _ in range(40):
        mid_lambda = 0.5 * (left_eval["lambda"] + right_eval["lambda"])
        mid_eval = cached_eval(mid_lambda, initial_beta=left_eval["beta"])
        recent_support_sizes.append(mid_eval["support_size"])
        recent_lambdas.append(mid_lambda)
        if len(recent_support_sizes) > 5:
            recent_support_sizes.pop(0)
            recent_lambdas.pop(0)

        if mid_eval["support_size"] == target_m:
            best_eval = mid_eval
            break

        if (
            len(recent_support_sizes) >= 4
            and len(set(recent_support_sizes[-4:])) == 1
        ):
            plateau_size = recent_support_sizes[-1]
            print(f"Support size is stuck at {plateau_size}. Jumping to nearby lambda values.")
            local_step = max(abs(right_eval["lambda"] - left_eval["lambda"]), max(recent_lambdas) - min(recent_lambdas), 1.0)
            jump_eval, visited = search_nearby_lambdas(
                X, Y, mid_lambda, local_step, target_m, total_params, threshold, visited
            )

            if jump_eval is not None and jump_eval["support_size"] == target_m:
                best_eval = jump_eval
                break

            if jump_eval is not None:
                if jump_eval["support_size"] > target_m:
                    left_eval = jump_eval
                else:
                    right_eval = jump_eval
                recent_support_sizes = []
                recent_lambdas = []
                continue

        if mid_eval["support_size"] > target_m:
            left_eval = mid_eval
        else:
            right_eval = mid_eval

    if best_eval is None:
        local_grid = np.linspace(left_eval["lambda"], right_eval["lambda"], 25)
        for lmbda in local_grid:
            local_eval = cached_eval(lmbda, initial_beta=left_eval["beta"])
            if local_eval["support_size"] == target_m:
                best_eval = local_eval
                break

    if best_eval is None:
        exact_candidates = [record for record in visited.values() if record["support_size"] == target_m]
        if exact_candidates:
            best_eval = min(exact_candidates, key=lambda item: item["lambda"])

    if best_eval is None:
        raise RuntimeError(
            f"Binary search did not find a lambda that yields exactly M={target_m} active parameters."
        )

    return (
        best_eval["lambda"],
        best_eval["beta"],
        best_eval["active_indices"],
        time.time() - search_start,
        sorted(visited.values(), key=lambda item: item["lambda"]),
    )


def calculate_true_Z(df, beta_true_df, model_spec, gamma=0.0):
    X, Y, param_names_ordered = build_feature_tensor(df, model_spec)
    beta_map = dict(zip(beta_true_df['beta_names'], beta_true_df['beta_values']))
    beta_vector = np.array([beta_map.get(name, 0.0) for name in param_names_ordered])
    z_val = negative_log_likelihood(beta_vector, X, Y) + gamma * np.sum(beta_vector ** 2)
    return z_val, beta_vector


def calculate_support_metrics(selected_params, true_params):
    pred_set, true_set = set(selected_params), set(true_params)
    tp = len(pred_set.intersection(true_set))
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def run_pipeline(M, model_spec, skip_existing=False):
    file_path = f"swiss_data/swissmetro_synthetic_sample_sparse_support_{M}.csv"
    output_path = f"estimation_result/lasso_beta_estimation_sparse_support_{M}.csv"

    if skip_existing and os.path.exists(output_path):
        print(f"Output {output_path} already exists, skip.")
        return

    df = pd.read_csv(file_path)
    df_beta_true = pd.read_csv(f"swiss_data/beta_sparse_support_{M}.csv")
    X, Y, param_names = build_feature_tensor(df, model_spec)
    total_params = len(param_names)

    print("\n==========================")
    print(f"LASSO benchmark for M = {M}")
    print("==========================")
    print("Step 1: grid search the L1 penalty until exactly M active parameters are selected.")

    best_lambda, lasso_betas, active_indices, search_time, _ = grid_search_lasso_exact_support(
        X, Y, M, total_params
    )

    selected_lasso_params = [param_names[i] for i in active_indices]
    print(f"LASSO-selected support: {sorted(selected_lasso_params)}")
    print("Step 2: refit the multinomial logit with beta_k = 0 outside the LASSO support.")
    final_betas, solve_time = refit_mnl_on_support(X, Y, active_indices, lasso_betas, total_params)
    final_betas = np.where(np.abs(final_betas) < 1e-6, 0.0, final_betas)

    selected_final_indices = get_active_indices(final_betas, threshold=1e-6)
    selected_final_params = [param_names[i] for i in selected_final_indices]

    z_true, beta_true_vector = calculate_true_Z(df, df_beta_true, model_spec)
    z_est, _ = calculate_true_Z(
        df,
        pd.DataFrame({"beta_names": param_names, "beta_values": final_betas}),
        model_spec
    )
    true_params = [param_names[i] for i in range(len(beta_true_vector)) if np.abs(beta_true_vector[i]) > 1e-6]
    metrics = calculate_support_metrics(selected_final_params, true_params)

    print(f"\nFinal selected parameters: {sorted(selected_final_params)}")
    print(f"True selected parameters: {sorted(true_params)}")
    print(f"Support recovery metrics: {metrics}")
    print(f"Objective comparison: Z(est)={z_est:.6f}, Z(true)={z_true:.6f}")

    output_df = pd.DataFrame({
        "beta_names": param_names,
        "beta_values": final_betas,
        "selected_by_lasso": np.isin(np.arange(total_params), active_indices).astype(int),
        "selected_final": np.isin(np.arange(total_params), selected_final_indices).astype(int),
        "best_lambda": [best_lambda] * total_params,
        "search_time": [round(search_time, 2)] * total_params,
        "solve_time": [round(solve_time, 2)] * total_params,
        "precision": [metrics["precision"]] * total_params,
        "recall": [metrics["recall"]] * total_params,
        "f1_score": [metrics["f1_score"]] * total_params,
        "z_est": [round(z_est, 6)] * total_params,
        "z_true": [round(z_true, 6)] * total_params,
    })

    os.makedirs("estimation_result", exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"Saved benchmark estimation to {output_path}")


if __name__ == "__main__":
    model_spec = pkl.load(open("swiss_data/Model_specification.pkl", "rb"))
    m_list = [3, 5, 7, 9, 11]

    for M in m_list:
        run_pipeline(M, model_spec, skip_existing=True)
