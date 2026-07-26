import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import cvxpy as cp
import pickle as pkl


import gurobipy as gp
from gurobipy import GRB

# ============================================================
# Utility: Build feature tensor
# ============================================================
def build_feature_tensor(df, model_spec):
    """
    Dynamically builds the feature tensor X and choice matrix Y.

    Logic:
    - X[0] (TRAIN): alternative-specific features only.
    - X[1] (SM): ASC + alternative-specific + SocialDemo.
    - X[2] (CAR): ASC + alternative-specific + SocialDemo.
    """
    N = len(df)
    modes = ['TRAIN', 'SM', 'CAR']  # Order must be consistent
    social_vars = model_spec.get('SocialDemo', [])

    # 1. Build Y (Choices)
    Y = np.zeros((N, len(modes)))
    Y[np.arange(N), df['CHOICE'].values - 1] = 1

    X = {}
    param_names_ordered = []

    for j, mode in enumerate(modes):
        cols = []

        # --- 1. ASC (Implicitly added for non-reference modes) ---
        if mode != 'TRAIN':
            cols.append(np.ones(N))
            param_names_ordered.append(f"ASC_{mode}")

        # --- 2. Alternative-specific features ---
        for feature in model_spec.get(mode, []):
            cols.append(df[feature].values)
            param_names_ordered.append(f"B_{feature}_{mode}")

        # --- 3. Social Demographics (Added to non-reference modes) ---
        if mode != 'TRAIN':
            for s_var in social_vars:
                cols.append(df[s_var].values)
                param_names_ordered.append(f"B_{s_var}_{mode}")

        # Stack columns for this alternative
        X[j] = np.column_stack(cols)

    return X, Y, param_names_ordered


# ============================================================
# Fast primal solver (ridge MNL)
# ============================================================
def solve_primal_fast(X, Y, s, gamma):
    N, J = Y.shape
    active_indices = np.where(s == 1)[0]
    M = len(active_indices)


    # Pre-filter X to only active columns to avoid repeated indexing in the loop
    X_reduced = []
    global_to_local = {}
    cursor = 0
    total_k = 0
    for j in range(J):
        Kj = X[j].shape[1]
        active_in_j = [k for k in range(Kj) if s[total_k + k] == 1]
        if active_in_j:
            X_reduced.append(X[j][:, active_in_j])
            for k_local, k_orig in enumerate(active_in_j):
                global_to_local[total_k + k_orig] = cursor + k_local
            cursor += len(active_in_j)
        else:
            X_reduced.append(None)
        total_k += Kj

    def get_probs(beta):
        V = np.zeros((N, J))
        curr_idx = 0
        for j in range(J):
            if X_reduced[j] is not None:
                num_cols = X_reduced[j].shape[1]
                V[:, j] = X_reduced[j] @ beta[curr_idx: curr_idx + num_cols]
                curr_idx += num_cols

        # Log-Sum-Exp trick for stability
        maxV = np.max(V, axis=1, keepdims=True)
        expV = np.exp(V - maxV)
        sumExpV = np.sum(expV, axis=1, keepdims=True)
        P = expV / sumExpV
        logsum = (maxV + np.log(sumExpV)).flatten()
        return P, logsum, V

    def objective(beta):
        P, logsum, V = get_probs(beta)
        ll = np.sum(logsum) - np.sum(Y * V)
        ridge = gamma * np.sum(beta ** 2)
        return ll + ridge

    def jacobian(beta):
        P, _, _ = get_probs(beta)
        grad = np.zeros(M)
        resid = P - Y
        curr_idx = 0
        for j in range(J):
            if X_reduced[j] is not None:
                num_cols = X_reduced[j].shape[1]
                # Vectorized gradient calculation: X^T * resid
                grad[curr_idx: curr_idx + num_cols] = X_reduced[j].T @ resid[:, j]
                curr_idx += num_cols
        return grad + 2 * gamma * beta

    beta0 = np.zeros(M)
    start = time.time()
    if M == 0:
        return -objective(np.zeros(M)), s
    # Using 'BFGS' or 'L-BFGS-B' with analytical jacobian
    res = minimize(
        objective, beta0, jac=jacobian, method="L-BFGS-B",
        tol=1e-12,
        options={"ftol": 1e-14, "gtol": 1e-14, "maxiter": 1000}
    )

    print(f"  Primal solve time: {time.time() - start:.4f}s")
    return -res.fun, res.x


# ============================================================
# Fast gradient from KKT: ∇Z = -γ β²
# ============================================================

def compute_gradient_correct(beta, s, X, Y, gamma, Z_val):
    N, J = Y.shape
    K = sum(X[j].shape[1] for j in range(J))
    grad = np.zeros(K)

    # 1. Compute Utilities (V) for current active s
    V = np.zeros((N, J))
    active_idx = 0
    global_idx = 0
    for j in range(J):
        Kj = X[j].shape[1]
        for k in range(Kj):
            if s[global_idx] == 1:
                V[:, j] += beta[active_idx] * X[j][:, k]
                active_idx += 1
            global_idx += 1

    # 2. Compute Probabilities (P)
    expV = np.exp(V - np.max(V, axis=1, keepdims=True))
    P = expV / np.sum(expV, axis=1, keepdims=True)

    # 3. Compute Gradient for ALL features (Active and Inactive)
    # Using the KKT optimality condition for the dual objective:
    # grad_k = -(1 / 4*gamma) * (Sum over i of (Y_ij - P_ij) * X_ijk)^2
    resid = Y - P
    global_idx = 0
    for j in range(J):
        Kj = X[j].shape[1]
        for k in range(Kj):
            # The sensitivity of the objective to including feature k
            res_temp = resid[:, j]
            x_temp = X[j][:, k]
            mult_temp = res_temp * x_temp
            score = np.sum(mult_temp)
            grad[global_idx] = - (1 / (4 * gamma)) * (score ** 2)
            global_idx += 1

    # ADD THIS: Scale the gradient vector so it's not "louder" than the Z value
    # This prevents the MILP from seeing fake valleys
    # max_total_change = abs(Z_val) * 0.5  # Limit predicted gain to 50% of current Z
    # current_norm = np.linalg.norm(grad)
    # if current_norm > max_total_change:
    #     grad = (grad / current_norm) * max_total_change

    return grad



def calculate_true_Z(df, beta_true_df, model_spec, gamma=1.0):
    """
    Calculates the Dual Objective Z(s) using the ground truth beta.
    Note: Z(s) in your solver is -Primal_Objective.
    """
    # 1. Build Feature Tensor (X) and Choices (Y)
    # Reusing your build_feature_tensor logic
    X, Y, param_names_ordered = build_feature_tensor(df, model_spec)
    N, J = Y.shape

    # 2. Map True Beta values to the correct order in PARAM_NAMES
    # Create a dictionary for lookup
    beta_map = dict(zip(beta_true_df['beta_names'], beta_true_df['beta_values']))
    beta_vector = np.array([beta_map.get(name, 0.0) for name in param_names_ordered])

    # 3. Compute Utilities (V)
    V = np.zeros((N, J))
    offset = 0
    for j in range(J):
        Kj = X[j].shape[1]
        # Slice the beta vector for this specific alternative
        beta_j = beta_vector[offset: offset + Kj]
        V[:, j] = X[j] @ beta_j
        offset += Kj

    # 4. Compute Negative Log-Likelihood (NLL)
    maxV = np.max(V, axis=1, keepdims=True)
    logsum = maxV + np.log(np.sum(np.exp(V - maxV), axis=1, keepdims=True))

    # term1: sum of logsumexp, term2: sum of observed utilities
    ll = np.sum(logsum.flatten() - np.sum(Y * V, axis=1))

    # 5. Add Ridge Penalty
    ridge = gamma * np.sum(beta_vector ** 2)

    primal_val = ll + ridge

    # In your solver's convention: Z_val = -primal_val
    z_val = -primal_val

    return z_val, beta_vector



# ============================================================
# Sparse outer MILP
# ============================================================


def sparse_dcm_solver(df, model_spec, M, greedy_start, rand_seed=42, gamma=1.0, max_iter=50):
    X, Y, param_names_ordered = build_feature_tensor(df, model_spec)
    K = len(param_names_ordered)

    # --- INITIALIZATION ---
    if greedy_start:
        print("Using Greedy Gradient Start...")
        # Evaluate gradients at beta = 0
        # At beta=0, P_ij = 1/J for all i,j
        J = Y.shape[1]
        P_initial = np.full(Y.shape, 1.0 / J)
        resid = Y - P_initial

        scores = []
        global_idx = 0
        for j in range(J):
            for k in range(X[j].shape[1]):
                # Score is the correlation between residue and feature
                score = np.abs(np.sum(resid[:, j] * X[j][:, k]))
                scores.append((score, global_idx))
                global_idx += 1

        # Sort by score magnitude and pick top M
        scores.sort(key=lambda x: x[0], reverse=True)
        top_indices = [idx for score, idx in scores[:M]]
        s = np.zeros(K)
        s[top_indices] = 1
    else:
        # Random initialization
        s = np.zeros(K)
        np.random.seed(rand_seed)
        s[np.random.choice(K, M, replace=False)] = 1

    # Random initialization
    s = np.zeros(K)
    np.random.seed(rand_seed)
    s[np.random.choice(K, M, replace=False)] = 1

    cuts = []
    rejected_supports = []
    best_Z = -np.inf
    best_s = s.copy()
    best_beta = None

    radius = 4  # Start with a wider search
    p = 0
    s_time = time.time()
    null_Z, _ = solve_primal_fast(X, Y, np.zeros(K), gamma)

    # solve_with_lazy_cuts(X, Y, M, gamma)

    while p < max_iter:
        print(f"\n--- Iteration {p} ---")

        # 1. Solve Primal
        Z_val, beta = solve_primal_fast(X, Y, s, gamma)
        grad = compute_gradient_correct(beta, s, X, Y, gamma, Z_val)


        # # 2. Evaluate quality
        if Z_val > best_Z + 1e-4:  # Improvement
            print(f"  [Improvement] New Z: {Z_val:.4f} > Best Z: {best_Z:.4f}")
            best_Z = Z_val
            # add old best to reject support
            rejected_supports.append(best_s.copy())
            best_s = s.copy()
            best_beta = beta.copy()
            # # Reset radius to allow local refinement of this new good area
            radius = 2
        else:
            print(f"  [Rejected] New Z: {Z_val:.4f} is worse than Best Z: {best_Z:.4f}")
            rejected_supports.append(s.copy())
            radius = min(4, radius + 2)
            print(f"  Expanding trust region radius to {radius} to escape trap.")


        # 3. Add the cut
        cuts.append((s.copy(), Z_val, grad))
        print(f"  total number of cuts: {len(cuts)}")
        # 4. Solve Master MILP
        s_time = time.time()
        # s_new, eta_new = solve_sparse_outer_with_gurobi(cuts, K, M, best_s, radius, gamma, rejected_supports)
        s_new, eta_new = solve_sparse_outer_with_radius(cuts, K, M, best_s, radius, rejected_supports, null_Z)
        print(f"  solve master problem time: {time.time() - s_time:.2f} seconds")
        # Convergence logic: Only stop if eta is very close to best_Z AND we have a large radius

        print(f"  Current Bound (eta): {eta_new:.4f} | Best Z: {best_Z:.4f}")
        if p > 0 and abs(eta_new - best_Z) < 1e-4: # and ((radius >= 4) or (radius >= K))
            print("  Convergence reached: Global neighborhood explored.")
            break

        s = s_new
        p += 1

    solve_time = time.time() - s_time
    return best_s, best_beta, solve_time, param_names_ordered


def solve_sparse_outer_with_radius(cuts, K, M, s_center, radius, rejected_supports, null_Z):
    s = cp.Variable(K, boolean=True)
    eta = cp.Variable()

    # 1. Standard Support Constraint
    constraints = [cp.sum(s) == M, eta >= null_Z]

    # 2. Stronger No-Good Cuts for rejected supports
    for s_rejected in rejected_supports:
        active = np.where(s_rejected > 0.5)[0]
        constraints.append(cp.sum(s[active]) <= M - 1)

    # 3. Trust Region (as a soft or hard constraint)
    # If the gap is large, we allow larger jumps
    constraints.append(cp.sum(cp.abs(s - s_center)) <= radius)

    # 4. Objective: The OA cuts
    # Use a small epsilon to ensure the solver prioritizes eta
    for (s_prev, Z_val, grad_val) in cuts:
        # eta must be >= the linear approximation from every point visited
        constraints.append(eta >= Z_val + grad_val @ (s - s_prev))
        a=1

    # Minimize eta (the upper bound of our -Primal)
    prob = cp.Problem(cp.Minimize(eta), constraints)
    prob.solve(solver=None, verbose=False)  # Or GRB/MOSEK if available

    return s.value.round(), eta.value



def calculate_f1_score(predicted_params, actual_params):
    """
    Calculates Precision, Recall, and F1 Score for support selection.

    Args:
        predicted_params (list): List of parameter names selected by the model.
        actual_params (list): List of ground truth parameter names.

    Returns:
        dict: Dictionary containing Precision, Recall, and F1 score.
    """
    pred_set = set(predicted_params)
    true_set = set(actual_params)

    # True Positives: Intersection of both sets
    tp = len(pred_set.intersection(true_set))

    # False Positives: In predicted but not in true
    fp = len(pred_set - true_set)

    # False Negatives: In true but not in predicted
    fn = len(true_set - pred_set)

    # Calculate metrics with safety checks for division by zero
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn
    }

#

# ============================================================
# Run
# ============================================================
if __name__ == "__main__":

    gamma_value = 10

    m_list = [3]

    model_spec = pkl.load(open('swiss_data/Model_specification.pkl', 'rb'))

    for M in m_list:
        df_beta = pd.read_csv(f"swiss_data/beta_sparse_support_{M}.csv")
        ###
        mode_seq = ['TRAIN','SM','CAR']
        all_para = list(df_beta['beta_names'])

        print(f"\n===== Solving for M = {M} =====")

        file_path = f"swiss_data/swissmetro_synthetic_sample_sparse_support_{M}.csv"
        df = pd.read_csv(file_path)


        s_opt, beta_values_active, compute_time, param_names_ordered = sparse_dcm_solver(df, model_spec, M, greedy_start=False, rand_seed=1,gamma=gamma_value, max_iter=100)

        K = len(param_names_ordered)

        selected_params = [param_names_ordered[i] for i in range(K) if s_opt[i] == 1]
        full_beta_vector = np.zeros(K)
        active_indices = np.where(s_opt == 1)[0]
        for i, val in enumerate(beta_values_active):
            full_beta_vector[active_indices[i]] = val

        # 3. Create DataFrame and Save
        results_df = pd.DataFrame({
            'beta_names': param_names_ordered,
            'beta_values': full_beta_vector,
            'computation_time': [round(compute_time,2)] * len(param_names_ordered),
        })

        output_filename = f"estimation_result/sparse_DCM_beta_estimation_sparse_support_{M}.csv"
        results_df.to_csv(output_filename, index=False)

        # Validation
        z_true, b_vec = calculate_true_Z(df, df_beta, model_spec, gamma=gamma_value)
        actual_params = [param_names_ordered[i] for i in range(len(b_vec)) if np.abs(b_vec[i]) > 1e-5]
        z_est, _ = calculate_true_Z(df, results_df, model_spec, gamma=gamma_value)

        print(f"\nFinal Selected Parameters: {sorted(selected_params)}")
        print(f"Actual Selected Parameters: {sorted(actual_params)}")

        print(f"\nResulting Z(est): {z_est:.6f} | Z(true): {z_true:.6f}")
        print(f"F1 Score: {calculate_f1_score(selected_params, actual_params)}")

    print("\nFinished.")
