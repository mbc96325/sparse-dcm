import time
import pickle as pkl
import multiprocessing as mp

import cvxpy as cp
import numpy as np
import pandas as pd
import os

# Shared dataset-agnostic feature tensor (defaults reproduce the Swissmetro setup).
from D00_common import build_feature_tensor


def calculate_true_Z(df, beta_true_df, model_spec, gamma=1.0):
    X, Y, param_names_ordered = build_feature_tensor(df, model_spec)
    beta_map = dict(zip(beta_true_df['beta_names'], beta_true_df['beta_values']))
    beta_vector = np.array([beta_map.get(name, 0.0) for name in param_names_ordered])

    V = np.zeros((len(df), Y.shape[1]))
    offset = 0
    for j in range(Y.shape[1]):
        Kj = X[j].shape[1]
        V[:, j] = X[j] @ beta_vector[offset: offset + Kj]
        offset += Kj

    maxV = np.max(V, axis=1, keepdims=True)
    logsum = maxV + np.log(np.sum(np.exp(V - maxV), axis=1, keepdims=True))
    ll = np.sum(logsum.flatten() - np.sum(Y * V, axis=1))
    ridge = gamma * np.sum(beta_vector ** 2)
    return ll + ridge, beta_vector


def calculate_f1_score(predicted_params, actual_params):
    pred_set, true_set = set(predicted_params), set(actual_params)
    tp = len(pred_set.intersection(true_set))
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"f1_score": round(f1, 4), "precision": round(precision, 4), "recall": round(recall, 4)}


def build_results_dataframe(param_names_ordered, beta_values, s_opt, compute_time, metrics, z_est, z_true, L_value):
    return pd.DataFrame({
        'beta_names': param_names_ordered,
        'beta_values': beta_values,
        'selected_final': s_opt.astype(int),
        'computation_time': [round(compute_time, 2)] * len(param_names_ordered),
        'precision': [metrics['precision']] * len(param_names_ordered),
        'recall': [metrics['recall']] * len(param_names_ordered),
        'f1_score': [metrics['f1_score']] * len(param_names_ordered),
        'z_est': [round(z_est, 6)] * len(param_names_ordered),
        'z_true': [round(z_true, 6)] * len(param_names_ordered),
        'L': [L_value] * len(param_names_ordered),
    })


def _solve_dcm_big_m_worker(
        df, M, model_spec, gamma, coefficient_bound,
        solver_name, solver_options, result_queue):
    X, Y, param_names = build_feature_tensor(df, model_spec)
    _, J = Y.shape
    K = len(param_names)

    beta = cp.Variable(K)
    s = cp.Variable(K, boolean=True)

    V_columns = []
    idx_start = 0
    for j in range(J):
        Kj = X[j].shape[1]
        V_j = X[j] @ beta[idx_start: idx_start + Kj]
        V_columns.append(cp.reshape(V_j, (Y.shape[0], 1), order='F'))
        idx_start += Kj
    V = cp.hstack(V_columns)

    nll = cp.sum(cp.log_sum_exp(V, axis=1)) - cp.sum(cp.multiply(Y, V))
    penalty = gamma * cp.sum_squares(beta)
    objective = cp.Minimize(nll + penalty)

    constraints = [
        cp.sum(s) <= M,
        beta <= coefficient_bound * s,
        beta >= -coefficient_bound * s,
    ]

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=solver_name, verbose=False, **solver_options)
        result_queue.put({
            "status": prob.status,
            "objective_value": prob.value,
            "beta_values": None if beta.value is None else np.array(beta.value).flatten(),
            "s_values": None if s.value is None else np.rint(np.array(s.value).flatten()).astype(int),
            "param_names": param_names,
            "solver_name": solver_name,
            "coefficient_bound": coefficient_bound,
            "bound_active": (
                beta.value is not None
                and np.max(np.abs(np.asarray(beta.value))) >= coefficient_bound - 1e-5
            ),
        })
    except Exception as exc:
        result_queue.put({
            "status": "error",
            "error": repr(exc),
            "solver_name": solver_name,
        })


def solve_dcm_big_m(
        df, M, model_spec, gamma=1.0, coefficient_bound=None,
        time_budget_sec=300):
    if gamma <= 0:
        raise ValueError("gamma must be positive to derive a valid coefficient bound.")
    num_alternatives = len([key for key in model_spec if key != "SocialDemo"])
    safe_bound = np.sqrt(len(df) * np.log(num_alternatives) / gamma)
    if coefficient_bound is None:
        coefficient_bound = safe_bound
    elif coefficient_bound + 1e-12 < safe_bound:
        raise ValueError(
            f"coefficient_bound={coefficient_bound:.6g} is below the valid "
            f"ridge bound {safe_bound:.6g}."
        )
    print(
        "Starting Big-M benchmark solve "
        f"(support budget={M}, coefficient bound={coefficient_bound:.4f}, "
        f"time budget={time_budget_sec}s)..."
    )
    start_time = time.time()
    # CVXPY models log_sum_exp with exponential cones. For the mixed-integer
    # version here, only solvers with MIP + exponential-cone support will work.
    solver_attempts = [
        # ("MOSEK", {}),
        # ("SCIP", {}),
        ("ECOS_BB", {"mi_max_iters": 1000}),
    ]

    last_error = None
    final_status = None
    final_solver = None
    last_result = None
    for solver_name, solver_options in solver_attempts:
        elapsed = time.time() - start_time
        remaining_time = time_budget_sec - elapsed
        if remaining_time <= 0:
            print(f"Big-M benchmark reached the {time_budget_sec}-second time budget before a solver finished.")
            break

        result_queue = mp.Queue()
        process = mp.Process(
            target=_solve_dcm_big_m_worker,
            args=(
                df, M, model_spec, gamma, coefficient_bound,
                solver_name, solver_options, result_queue,
            ),
        )
        process.start()
        process.join(timeout=remaining_time)

        if process.is_alive():
            process.terminate()
            process.join()
            last_error = f"Solver {solver_name} exceeded the remaining time budget ({remaining_time:.1f}s)."
            print(last_error)
            continue

        if result_queue.empty():
            last_error = f"Solver {solver_name} exited without returning a result."
            print(last_error)
            continue

        result = result_queue.get()
        final_status = result.get("status")
        final_solver = result.get("solver_name")
        last_result = result

        if final_status in ["optimal", "optimal_inaccurate"]:
            solve_time = time.time() - start_time
            beta_values = result["beta_values"]
            s_values = result["s_values"]
            beta_values[np.abs(beta_values) < 1e-6] = 0.0
            if result.get("bound_active"):
                final_status = f"{final_status}_bound_active"
            return s_values, beta_values, result["objective_value"], solve_time, result["param_names"], final_status

        if final_status == "error":
            last_error = result.get("error")
            print(f"Solver {solver_name} failed: {last_error}")
        else:
            last_error = f"Solver {solver_name} ended with status {final_status}."
            print(last_error)

    solve_time = time.time() - start_time

    if last_result is not None and last_result.get("beta_values") is not None and last_result.get("s_values") is not None:
        beta_values = last_result["beta_values"]
        s_values = last_result["s_values"]
        beta_values[np.abs(beta_values) < 1e-6] = 0.0
        if last_result.get("bound_active") and final_status is not None:
            final_status = f"{final_status}_bound_active"
        objective_value = last_result.get("objective_value")
        if objective_value is None:
            objective_value = np.nan
        return s_values, beta_values, objective_value, solve_time, last_result["param_names"], final_status

    X, _, param_names = build_feature_tensor(df, model_spec)
    fallback_beta = np.zeros(len(param_names))
    fallback_s = np.zeros(len(param_names), dtype=int)
    print(
        "No feasible solver output was returned. Writing fallback zero coefficients. "
        f"Final solver: {final_solver}, final status: {final_status}, last error: {last_error}"
    )
    return fallback_s, fallback_beta, np.nan, solve_time, param_names, final_status if final_status is not None else "no_solution"


if __name__ == "__main__":
    gamma_value = 1.0
    m_list = [3, 5, 7, 9, 11]
    time_budget_sec = 300
    skip_existing = False
    model_spec = pkl.load(open('swiss_data/Model_specification.pkl', 'rb'))

    for M in m_list:
        print(f"\n===== Solving Big-M benchmark for support budget {M} =====")
        if skip_existing and os.path.exists(f"estimation_result/MINLP_benchmark_sparse_support_{M}.csv"):
            print(f"Big-M benchmark for support budget {M} exists, skipping...")
            continue
        file_path = f"swiss_data/swissmetro_synthetic_sample_sparse_support_{M}.csv"
        df = pd.read_csv(file_path)
        df_beta = pd.read_csv(f"swiss_data/beta_sparse_support_{M}.csv")
        num_alternatives = len([key for key in model_spec if key != "SocialDemo"])
        coefficient_bound = np.sqrt(
            len(df) * np.log(num_alternatives) / gamma_value
        )

        s_opt, beta_values, z_est, compute_time, param_names_ordered, solver_status = solve_dcm_big_m(
            df, M, model_spec, gamma=gamma_value,
            coefficient_bound=coefficient_bound, time_budget_sec=time_budget_sec
        )

        selected_params = [param_names_ordered[i] for i in range(len(s_opt)) if s_opt[i] == 1]
        z_true, b_vec = calculate_true_Z(df, df_beta, model_spec, gamma=gamma_value)
        actual_params = [param_names_ordered[i] for i in range(len(b_vec)) if np.abs(b_vec[i]) > 1e-5]
        metrics = calculate_f1_score(selected_params, actual_params)

        results_df = build_results_dataframe(
            param_names_ordered, beta_values, s_opt, compute_time, metrics,
            z_est, z_true, coefficient_bound
        )
        results_df.to_csv(f"estimation_result/MINLP_benchmark_sparse_support_{M}.csv", index=False)

        print(f"Solver status: {solver_status}")
        print(f"\nFinal Selected Parameters: {sorted(selected_params)}")
        print(f"Actual Selected Parameters: {sorted(actual_params)}")
        print(f"\nResulting Z(est): {z_est:.6f} | Z(true): {z_true:.6f}")
        print(f"Support recovery metrics: {metrics}")
