import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import cvxpy as cp
from itertools import product



# ============================================================
# Utility: Build feature tensor x_{n,j}^{(k)}
# ============================================================
def build_feature_tensor(df):
    """
    Returns:
        X : dict[j] -> (N, K_j)
        Y : (N, J) one-hot choice
    """
    N = len(df)
    J = 3  # TRAIN, SM, CAR

    # Choice encoding
    Y = np.zeros((N, J))
    Y[np.arange(N), df['CHOICE'].values - 1] = 1

    # Build feature dictionary per alternative
    X = {}

    # TRAIN
    X[0] = np.column_stack([
        df['TRAIN_TT'],
        df['TRAIN_CO'],
        df['TRAIN_HE'],
    ])

    # SM
    X[1] = np.column_stack([
        np.ones(N),
        df['SM_TT'],
        df['SM_CO'],
        df['GROUP_2'],
        df['GA']
    ])

    # CAR
    X[2] = np.column_stack([
        np.ones(N),
        df['CAR_TT'],
        df['CAR_CO'],
        df['GROUP_2'],
        df['GA']
    ])

    return X, Y


# ============================================================
# Solve Dual DCM (Eq. dual_specify)
# ============================================================
def solve_dual_dcm(X, Y, s, gamma):
    """
    Solve the dual problem with fixed support s.
    """
    N, J = Y.shape

    # Flatten alpha variables
    alpha = cp.Variable((N, J))

    # entropy term
    entropy = cp.sum(cp.entr(alpha + Y))

    # quadratic term
    quad_term = 0

    # Map s into per-alternative structure
    offset = 0
    for j in range(J):
        Kj = X[j].shape[1]
        for k in range(Kj):
            if s[offset + k] == 1:
                expr = cp.sum(cp.multiply(alpha[:, j], X[j][:, k]))
                quad_term += cp.square(expr)
        offset += Kj


    objective = cp.Maximize(
        entropy - (1 / (4 * gamma)) * quad_term
    )

    constraints = [
        alpha + Y >= 0,
        cp.sum(alpha + Y, axis=1) == 1
    ]

    prob = cp.Problem(objective, constraints)
    print('start dual dcm maximization')
    s_time = time.time()
    prob.solve(solver=cp.SCS, verbose=False)
    print('Finished dual dcm maximization, time taken: {:.2f}s'.format(time.time()-s_time))
    return prob.value, alpha.value


# ============================================================
# Gradient computation
# ============================================================
def compute_gradient(alpha, X, s, gamma):
    """
    Compute ∇_s Z(s)
    """
    N, J = alpha.shape
    grad = []
    offset = 0

    for j in range(J):
        Kj = X[j].shape[1]
        for k in range(Kj):
            val = np.sum(alpha[:, j] * X[j][:, k])
            g = - (1 / (4 * gamma)) * val ** 2
            grad.append(g)
        offset += Kj

    return np.array(grad)


# ============================================================
# Solve Sparse Outer Master (cutting-plane MILP)
# ============================================================
def solve_sparse_outer(cuts, K, M):
    """
    Solve:
        min η
        s.t η >= Z(s') + (s - s')^T grad(s')   ∀ s' in cuts
        sum s = M
        s in {0,1}
    """

    s = cp.Variable(K, boolean=True)
    eta = cp.Variable()

    constraints = [
        cp.sum(s) == M
    ]

    for (s_prev, Z_val, grad_val) in cuts:
        constraints.append(
            eta >= Z_val + grad_val @ (s - s_prev)
        )

    prob = cp.Problem(cp.Minimize(eta), constraints)
    print('Start Integer for sparsity selection')
    s_time = time.time()
    prob.solve(verbose=False)
    print('End Integer for sparsity selection, time taken: {:.2f}s'.format(time.time()-s_time))
    return s.value.round(), eta.value


# ============================================================
# Main Sparse DCM Solver (Algorithm 1)
# ============================================================
def sparse_dcm_solver(df, M, K, rand_seed=42, gamma=1.0, max_iter=20):
    X, Y = build_feature_tensor(df)

    # Initial support (random M features)
    s = np.zeros(K)
    np.random.seed(rand_seed)
    s[np.random.choice(K, M, replace=False)] = 1

    eta = -np.inf
    cuts = []

    p = 0

    while p < max_iter:

        print(f"Iteration {p}")

        Z_val, alpha = solve_dual_dcm(X, Y, s, gamma)
        grad = compute_gradient(alpha, X, s, gamma)

        cuts.append((s.copy(), Z_val, grad))

        s_new, eta_new = solve_sparse_outer(cuts, K, M)
        selected_params = [PARAM_NAMES[i] for i in range(K) if s_new[i] == 1]
        print(f'*** {selected_params} ***')
        print(f'eta: {eta}, Z_val: {Z_val}')
        if eta >= Z_val - 1e-4:
            break


        s = s_new
        eta = eta_new
        p += 1

    return s

if __name__ == '__main__':
    # =========================
    # Global parameter list
    # =========================
    PARAM_NAMES = [
        'B_TRAIN_TT_TRAIN', 'B_TRAIN_CO_TRAIN', 'B_TRAIN_HE_TRAIN',
        'ASC_SM', 'B_SM_TT_SM', 'B_SM_CO_SM', 'B_GROUP_2_SM', 'B_GA_SM',
        'ASC_CAR', 'B_CAR_TT_CAR', 'B_CAR_CO_CAR', 'B_GROUP_2_CAR', 'B_GA_CAR'
    ]

    K = len(PARAM_NAMES)

    # ============================================================
    # Run for all M
    # ============================================================
    m_list = [3]

    results = {}

    for M in m_list:
        print(f"\n===== Solving for M = {M} =====")
        file_path = f"swiss_data/swissmetro_synthetic_sample_sparse_support_{M}.csv"
        df = pd.read_csv(file_path)

        s_opt = sparse_dcm_solver(df, M, K, gamma=1)

        selected_params = [PARAM_NAMES[i] for i in range(K) if s_opt[i] == 1]

        results[M] = {
            "support_vector": s_opt,
            "selected_params": selected_params
        }
        print(results[M])

    print("\nFinished.")