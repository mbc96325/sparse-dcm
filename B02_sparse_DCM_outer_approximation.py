import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy
import cvxpy as cp
import pickle as pkl

# Dataset-agnostic feature tensor shared across the whole pipeline. The defaults
# (choice column ``CHOICE``, first alternative as reference) reproduce the
# original hardcoded Swissmetro behaviour exactly.
from D00_common import build_feature_tensor


# ============================================================
# Primal solver and dual-feasible OA cut
# ============================================================
def solve_primal(X, Y, s, gamma):
    if gamma <= 0:
        raise ValueError("gamma must be positive for the outer-approximation gradient.")

    N, J = Y.shape
    K_total = len(s)
    active_indices = np.where(s == 1)[0]
    M_active = len(active_indices)

    # Pre-filter X to only active columns
    X_reduced = []
    cursor = 0
    for j in range(J):
        Kj = X[j].shape[1]
        active_in_j = [k for k in range(Kj) if s[cursor + k] == 1]
        X_reduced.append(X[j][:, active_in_j] if active_in_j else None)
        cursor += Kj

    def get_stats(beta):
        V = np.zeros((N, J))
        curr_idx = 0
        for j in range(J):
            if X_reduced[j] is not None:
                num_cols = X_reduced[j].shape[1]
                V[:, j] = X_reduced[j] @ beta[curr_idx: curr_idx + num_cols]
                curr_idx += num_cols

        maxV = np.max(V, axis=1, keepdims=True)
        expV = np.exp(V - maxV)
        sumExpV = np.sum(expV, axis=1, keepdims=True)
        P = expV / sumExpV
        logsum = (maxV + np.log(sumExpV)).flatten()
        nll = np.sum(logsum - np.sum(Y * V, axis=1))
        return float(nll), P

    def objective(beta):
        nll, _ = get_stats(beta)
        return nll + gamma * np.sum(beta ** 2)

    def jacobian(beta):
        _, P = get_stats(beta)
        grad = np.zeros(M_active)
        resid = P - Y
        curr_idx = 0
        for j in range(J):
            if X_reduced[j] is not None:
                num_cols = X_reduced[j].shape[1]
                grad[curr_idx: curr_idx + num_cols] = X_reduced[j].T @ resid[:, j]
                curr_idx += num_cols
        return grad + 2 * gamma * beta

    start = time.time()
    if M_active > 0:
        res = minimize(objective, np.zeros(M_active), jac=jacobian, method="L-BFGS-B",
                       tol=1e-12, options={"ftol": 1e-14, "gtol": 1e-14})
        beta_opt = res.x
    else:
        beta_opt = np.array([])

    nll, P = get_stats(beta_opt)

    # The residual alpha = P - Y is dual feasible even when the numerical
    # primal solve is not exact. It therefore yields a valid affine lower bound.
    value_gradient = np.zeros(K_total)
    resid = P - Y

    global_cursor = 0
    for j in range(J):
        Kj = X[j].shape[1]
        for k in range(Kj):
            score = np.sum(resid[:, j] * X[j][:, k])
            value_gradient[global_cursor + k] = -(score ** 2) / (4 * gamma)
        global_cursor += Kj

    primal_value = float(nll + gamma * np.sum(beta_opt ** 2))
    dual_value = float(-np.sum(xlogy(P, P)) + value_gradient @ s)
    primal_dual_gap = float(abs(primal_value - dual_value))
    gradient_norm = float(np.max(np.abs(jacobian(beta_opt)))) if M_active else 0.0
    diagnostics = {
        "solver_success": bool(M_active == 0 or res.success),
        "solver_message": "empty support" if M_active == 0 else str(res.message),
        "primal_dual_gap": primal_dual_gap,
        "gradient_inf_norm": gradient_norm,
    }

    print(f"  Primal solve time: {time.time() - start:.4f}s")
    return beta_opt, primal_value, dual_value, value_gradient, diagnostics


# ============================================================
# Solver configuration for the outer-approximation algorithm. The default
# (everything on) is the full method used in the main experiments.
# ============================================================
DEFAULT_SOLVER_CONFIG = {
    "use_trust_region": True,     # trust-region constraint around the incumbent (paper Eq. 11)
    "use_no_good_cuts": True,     # no-good cuts forbidding revisited supports (paper Eq. 12)
}


def resolve_config(config):
    merged = dict(DEFAULT_SOLVER_CONFIG)
    if config:
        unknown = set(config) - set(DEFAULT_SOLVER_CONFIG)
        if unknown:
            raise KeyError(f"Unknown solver-config keys {sorted(unknown)}.")
        merged.update(config)
    return merged


# ============================================================
# Master MILP with outer-approximation cuts (minimization)
# ============================================================
def solve_master(cuts, K, M, s_center, radius, rejected_supports,
                 config, stats, force_global=False):
    """Solve the master MILP. ``config`` toggles the trust region and no-good
    cuts; ``stats`` is a mutable dict whose ``n_master_solves`` counter is
    incremented for every actual Gurobi solve (including fallback attempts).

    A trust-region solve proposes a local candidate. A solve with
    ``force_global=True`` removes the trust region and is the only solve whose
    objective can certify a global lower bound.
    """

    def solve_with_settings(trust_radius, active_rejected_supports, use_trust_region):
        s = cp.Variable(K, boolean=True)
        eta = cp.Variable()

        constraints = [cp.sum(s) <= M]
        if use_trust_region:
            constraints.append(cp.sum(cp.abs(s - s_center)) <= trust_radius)

        for s_rejected in active_rejected_supports:
            active = np.where(s_rejected > 0.5)[0]
            inactive = np.where(s_rejected <= 0.5)[0]
            hamming_terms = []
            if active.size:
                hamming_terms.append(cp.sum(1 - s[active]))
            if inactive.size:
                hamming_terms.append(cp.sum(s[inactive]))
            constraints.append(sum(hamming_terms) >= 1)

        for s_prev, objective_prev, gradient_prev in cuts:
            # Outer-approximation cut on the aggregate objective (paper Eq. 9/13).
            constraints.append(
                eta >= objective_prev + gradient_prev @ (s - s_prev)
            )

        prob = cp.Problem(cp.Minimize(eta), constraints)
        stats["n_master_solves"] += 1
        try:
            prob.solve(
                solver=cp.GUROBI,
                verbose=False,
                reoptimize=True,
                Threads=1,
            )
        except Exception as exc:
            print("Master Problem Warning: GUROBI solve failed with", repr(exc))
            return None, None, "solver_error"

        if prob.status in ["optimal", "optimal_inaccurate"]:
            return s.value.round(), prob.value, prob.status
        return None, None, prob.status

    active_rejected_supports = rejected_supports if config["use_no_good_cuts"] else []
    if force_global:
        fallback_attempts = [
            {
                "trust_radius": K,
                "rejected": active_rejected_supports,
                "use_trust_region": False,
                "label": "global_check",
            },
        ]
    elif config["use_trust_region"]:
        fallback_attempts = [
            {"trust_radius": radius, "rejected": active_rejected_supports, "use_trust_region": True, "label": "local"},
            {"trust_radius": min(K, max(radius + 2, radius * 2)), "rejected": active_rejected_supports, "use_trust_region": True, "label": "expanded_radius"},
            {"trust_radius": K, "rejected": active_rejected_supports, "use_trust_region": False, "label": "global_fallback"},
        ]
    else:
        fallback_attempts = [
            {"trust_radius": K, "rejected": active_rejected_supports, "use_trust_region": False, "label": "global"},
        ]

    last_status = "not_solved"
    last_is_global = force_global or not config["use_trust_region"]
    for attempt in fallback_attempts:
        last_is_global = not attempt["use_trust_region"]
        s_candidate, eta_candidate, status = solve_with_settings(
            attempt["trust_radius"],
            attempt["rejected"],
            use_trust_region=attempt["use_trust_region"],
        )
        last_status = status
        if s_candidate is not None:
            if attempt["label"] not in ("local", "global"):
                print(f"  Master fallback used: {attempt['label']}")
            return s_candidate, eta_candidate, status, not attempt["use_trust_region"]

    return None, None, last_status, last_is_global


# ============================================================
# Main Solver Loop
# ============================================================
def sparse_dcm_solver(df, model_spec, M, greedy_start, rand_seed=42, gamma=1.0, max_iter=50,
                      config=None, return_stats=False):
    """Solve the sparse DCM by outer approximation.

    ``config`` is a dict toggling the algorithmic components (see
    ``DEFAULT_SOLVER_CONFIG``) for controlled experiments; ``None`` means the full
    method. When ``return_stats`` is True a fifth return value is appended: a
    dict of computational metrics (master/primal solve counts, OA-cut rounds,
    optimality gap, iterations, status).
    """
    config = resolve_config(config)
    X, Y, param_names = build_feature_tensor(df, model_spec)
    K, J = len(param_names), Y.shape[1]
    if M < 0 or M > K:
        raise ValueError(f"M must satisfy 0 <= M <= {K}; got {M}.")

    # Initialize
    s = np.zeros(K)
    np.random.seed(rand_seed)
    if M:
        s[np.random.choice(K, M, replace=False)] = 1

    cuts = []
    excluded_supports = []
    excluded_support_keys = set()
    best_Z = np.inf # Initialized to infinity for minimization
    best_s = s.copy()
    best_beta = None
    radius = 4

    stats = {
        "n_master_solves": 0,
        "n_primal_solves": 0,
        "n_oa_cuts": 0,
        "n_unique_supports": 0,
        "n_repeated_supports": 0,
        "n_rejected_supports": 0,
        "n_no_good_cuts": 0,
        "optimality_gap": None,
        "global_lower_bound": None,
        "n_global_master_checks": 0,
        "max_inner_primal_dual_gap": 0.0,
        "n_inner_solver_warnings": 0,
        "n_iterations": 0,
        "status": "max_iter",
    }
    seen_supports = set()

    global_lower_bound = None
    tolerance = 1e-3
    for p in range(max_iter):
        print(f"\n--- Iteration {p} ---")
        stats["n_iterations"] = p + 1
        support_key = tuple(np.flatnonzero(s > 0.5))
        if support_key in seen_supports:
            stats["n_repeated_supports"] += 1
        seen_supports.add(support_key)
        stats["n_unique_supports"] = len(seen_supports)

        # 1. Solve the active-support primal and construct a dual-feasible cut.
        beta_a, current_Z, cut_value, value_gradient, inner_diag = solve_primal(
            X, Y, s, gamma
        )
        stats["n_primal_solves"] += 1
        stats["max_inner_primal_dual_gap"] = max(
            stats["max_inner_primal_dual_gap"],
            inner_diag["primal_dual_gap"],
        )
        inner_tolerance = 1e-7 * max(1.0, abs(current_Z))
        if not inner_diag["solver_success"]:
            stats["n_inner_solver_warnings"] += 1

        # The primal value is feasible and therefore remains a valid incumbent
        # even when the inner primal-dual gap is too large for certification.
        if current_Z < best_Z - 1e-4:
            print(f"  [Improvement] New Z: {current_Z:.4f} < Best Z: {best_Z:.4f}")
            best_Z, best_s, best_beta = current_Z, s.copy(), beta_a.copy()
            if config["use_trust_region"]:
                radius = 2
        else:
            print(f"  [Rejected] New Z: {current_Z:.4f} is worse than Best Z: {best_Z:.4f}")
            stats["n_rejected_supports"] += 1

        if inner_diag["primal_dual_gap"] > inner_tolerance:
            stats["status"] = "inner_failed"
            print(
                "  Inner solve warning: primal-dual gap "
                f"{inner_diag['primal_dual_gap']:.3e} exceeds "
                f"tolerance {inner_tolerance:.3e}."
            )
            break

        if config["use_no_good_cuts"] and support_key not in excluded_support_keys:
            excluded_supports.append(s.copy())
            excluded_support_keys.add(support_key)
            stats["n_no_good_cuts"] = len(excluded_supports)

        cuts.append((s.copy(), cut_value, value_gradient))
        stats["n_oa_cuts"] = len(cuts)

        s_new, eta_new, master_status, master_is_global = solve_master(
            cuts, K, M, best_s, radius, excluded_supports, config, stats
        )
        if s_new is None:
            if master_is_global and master_status == "infeasible":
                global_lower_bound = best_Z
                stats["status"] = "optimal"
                print("  Global master exhausted all unevaluated supports.")
            else:
                stats["status"] = "master_failed"
                print(f"  Master Problem Warning: no candidate returned ({master_status}).")
            break

        master_is_certified = master_status == "optimal"
        if master_is_global and master_is_certified:
            bound_label = "Global lower bound"
        elif master_is_global:
            bound_label = "Global master value (uncertified)"
        else:
            bound_label = "Local master value"
        print(f"  {bound_label}: {eta_new:.4f} | Best Z: {best_Z:.4f}")

        if master_is_global:
            if master_is_certified:
                global_lower_bound = min(best_Z, float(eta_new))
                if eta_new >= best_Z - tolerance:
                    stats["status"] = "optimal"
                    print("  Convergence reached: global master bound closed.")
                    break
            else:
                print(
                    f"  Master status {master_status} cannot certify a lower bound."
                )
        elif eta_new >= best_Z - tolerance:
            stats["n_global_master_checks"] += 1
            global_s, global_eta, global_status, _ = solve_master(
                cuts, K, M, best_s, K, excluded_supports, config, stats,
                force_global=True,
            )
            if global_s is None:
                if global_status == "infeasible":
                    global_lower_bound = best_Z
                    stats["status"] = "optimal"
                    print("  Convergence reached: all unevaluated supports exhausted.")
                else:
                    stats["status"] = "master_failed"
                    print(f"  Global master check failed ({global_status}).")
                break
            if global_status == "optimal":
                global_lower_bound = min(best_Z, float(global_eta))
                print(f"  Global lower bound: {global_eta:.4f} | Best Z: {best_Z:.4f}")
            else:
                print(
                    "  Global master returned an uncertified candidate "
                    f"({global_status}); its objective is not used as a bound."
                )
            if global_status == "optimal" and global_eta >= best_Z - tolerance:
                stats["status"] = "optimal"
                print("  Convergence reached: global master bound closed.")
                break
            s_new = global_s

        s = s_new

    if stats["status"] == "max_iter" and cuts:
        stats["n_global_master_checks"] += 1
        _, final_eta, final_status, _ = solve_master(
            cuts, K, M, best_s, K, excluded_supports, config, stats,
            force_global=True,
        )
        if final_eta is not None and final_status == "optimal":
            global_lower_bound = min(best_Z, float(final_eta))
            if final_eta >= best_Z - tolerance:
                stats["status"] = "optimal"
        elif final_status == "infeasible":
            global_lower_bound = best_Z
            stats["status"] = "optimal"

    if global_lower_bound is not None and np.isfinite(best_Z):
        stats["global_lower_bound"] = float(global_lower_bound)
        stats["optimality_gap"] = float(max(0.0, best_Z - global_lower_bound))

    if return_stats:
        return best_s, best_beta, best_Z, param_names, stats
    return best_s, best_beta, best_Z, param_names


# ============================================================
# Utility functions (Preserved)
# ============================================================
def calculate_true_Z(df, beta_true_df, model_spec, gamma=1.0):
    X, Y, param_names_ordered = build_feature_tensor(df, model_spec)
    N, J = Y.shape
    beta_map = dict(zip(beta_true_df['beta_names'], beta_true_df['beta_values']))
    beta_vector = np.array([beta_map.get(name, 0.0) for name in param_names_ordered])
    V = np.zeros((N, J))
    offset = 0
    for j in range(J):
        Kj = X[j].shape[1]
        beta_j = beta_vector[offset: offset + Kj]
        V[:, j] = X[j] @ beta_j
        offset += Kj
    maxV = np.max(V, axis=1, keepdims=True)
    logsum = maxV + np.log(np.sum(np.exp(V - maxV), axis=1, keepdims=True))
    ll = np.sum(logsum.flatten() - np.sum(Y * V, axis=1))
    ridge = gamma * np.sum(beta_vector ** 2)
    # Return positive value for comparison
    return (ll + ridge), beta_vector


def calculate_f1_score(predicted_params, actual_params):
    pred_set, true_set = set(predicted_params), set(actual_params)
    tp = len(pred_set.intersection(true_set))
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"f1_score": round(f1, 4), "precision": round(precision, 4), "recall": round(recall, 4)}


def build_results_dataframe(param_names_ordered, beta_values_active, s_opt, compute_time, metrics, z_est, z_true):
    full_beta_vector = np.zeros(len(param_names_ordered))
    active_indices = np.where(s_opt == 1)[0]
    for i, val in enumerate(beta_values_active):
        full_beta_vector[active_indices[i]] = val

    return pd.DataFrame({
        'beta_names': param_names_ordered,
        'beta_values': full_beta_vector,
        'selected_final': s_opt.astype(int),
        'computation_time': [round(compute_time, 2)] * len(param_names_ordered),
        'precision': [metrics['precision']] * len(param_names_ordered),
        'recall': [metrics['recall']] * len(param_names_ordered),
        'f1_score': [metrics['f1_score']] * len(param_names_ordered),
        'z_est': [round(z_est, 6)] * len(param_names_ordered),
        'z_true': [round(z_true, 6)] * len(param_names_ordered),
    })


# ============================================================
# Run Script
# ============================================================
if __name__ == "__main__":
    gamma_value = 1
    m_list = [3, 5, 7, 9, 11]
    model_spec = pkl.load(open('swiss_data/Model_specification.pkl', 'rb'))

    for M in m_list:
        df_beta = pd.read_csv(f"swiss_data/beta_sparse_support_{M}.csv")
        print(f"\n===== Solving for M = {M} =====")
        file_path = f"swiss_data/swissmetro_synthetic_sample_sparse_support_{M}.csv"
        df = pd.read_csv(file_path)

        start_solve = time.time()
        s_opt, beta_values_active, _, param_names_ordered = sparse_dcm_solver(
            df, model_spec, M, greedy_start=False, rand_seed=1, gamma=gamma_value, max_iter=100
        )
        compute_time = time.time() - start_solve

        selected_params = [param_names_ordered[i] for i in range(len(s_opt)) if s_opt[i] == 1]
        z_true, b_vec = calculate_true_Z(df, df_beta, model_spec, gamma=gamma_value)
        actual_params = [param_names_ordered[i] for i in range(len(b_vec)) if np.abs(b_vec[i]) > 1e-5]
        full_beta_df = pd.DataFrame({
            'beta_names': param_names_ordered,
            'beta_values': np.zeros(len(param_names_ordered)),
        })
        active_indices = np.where(s_opt == 1)[0]
        for i, val in enumerate(beta_values_active):
            full_beta_df.loc[active_indices[i], 'beta_values'] = val

        z_est, _ = calculate_true_Z(df, full_beta_df, model_spec, gamma=gamma_value)
        metrics = calculate_f1_score(selected_params, actual_params)

        results_df = build_results_dataframe(
            param_names_ordered, beta_values_active, s_opt, compute_time, metrics, z_est, z_true
        )
        results_df.to_csv(f"estimation_result/sparse_DCM_beta_estimation_sparse_support_{M}.csv", index=False)

        print(f"\nFinal Selected Parameters: {sorted(selected_params)}")
        print(f"Actual Selected Parameters: {sorted(actual_params)}")

        print(f"\nResulting Z(est): {z_est:.6f} | Z(true): {z_true:.6f}")
        print(f"Support recovery metrics: {metrics}")
