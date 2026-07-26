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
    s = np.asarray(s, dtype=float)
    if np.any(s < -1e-10) or np.any(s > 1 + 1e-10):
        raise ValueError("Selection weights must lie in [0, 1].")
    active_indices = np.where(s > 1e-10)[0]
    M_active = len(active_indices)
    active_weights = s[active_indices]

    # Pre-filter X to only active columns
    X_reduced = []
    cursor = 0
    for j in range(J):
        Kj = X[j].shape[1]
        active_in_j = [k for k in range(Kj) if s[cursor + k] > 1e-10]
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
        return nll + gamma * np.sum(beta ** 2 / active_weights)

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
        return grad + 2 * gamma * beta / active_weights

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

    primal_value = float(nll + gamma * np.sum(beta_opt ** 2 / active_weights))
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


def _squared_k_support_penalty(beta, max_selected):
    """Return the squared k-support norm, its gradient, and minimizing weights."""
    beta = np.asarray(beta, dtype=float)
    K = len(beta)
    if max_selected < 0 or max_selected > K:
        raise ValueError("max_selected must lie between zero and len(beta).")
    if max_selected == 0:
        if np.any(np.abs(beta) > 1e-12):
            return np.inf, np.full(K, np.nan), np.zeros(K)
        return 0.0, np.zeros(K), np.zeros(K)
    if max_selected == K:
        return float(beta @ beta), 2 * beta, np.ones(K)

    magnitudes = np.abs(beta)
    nonzero = np.flatnonzero(magnitudes > 1e-14)
    if len(nonzero) <= max_selected:
        selection = np.zeros(K)
        selection[nonzero] = 1
        return float(beta @ beta), 2 * beta, selection

    order = np.argsort(-magnitudes, kind="stable")
    sorted_magnitudes = magnitudes[order]
    saturated = None
    threshold = None
    for q in range(max_selected):
        candidate = float(
            sorted_magnitudes[q:].sum() / (max_selected - q)
        )
        upper_ok = q == 0 or sorted_magnitudes[q - 1] >= candidate - 1e-12
        lower_ok = sorted_magnitudes[q] <= candidate + 1e-12
        if upper_ok and lower_ok:
            saturated = q
            threshold = candidate
            break
    if saturated is None:
        saturated = max_selected - 1
        threshold = float(sorted_magnitudes[saturated:].sum())

    selection_sorted = np.minimum(1.0, sorted_magnitudes / threshold)
    selection = np.empty(K)
    selection[order] = selection_sorted
    positive = selection > 1e-14
    value = float(np.sum(beta[positive] ** 2 / selection[positive]))
    gradient = np.zeros(K)
    gradient[positive] = 2 * beta[positive] / selection[positive]
    return value, gradient, selection


def solve_perspective_relaxation(X, Y, max_selected, gamma, stats,
                                 initial_beta=None):
    """Solve the root relaxation via the equivalent squared k-support norm."""
    if gamma <= 0:
        raise ValueError("gamma must be positive for the perspective relaxation.")

    N, J = Y.shape
    blocks = [X[j] for j in range(J)]
    block_sizes = [block.shape[1] for block in blocks]
    K = sum(block_sizes)
    start = time.time()
    stats["n_perspective_root_solves"] += 1
    if max_selected == 0:
        beta_value = np.zeros(K)
        result = None
    else:
        def get_stats(beta):
            utilities = np.zeros((N, J))
            cursor = 0
            for j, block_size in enumerate(block_sizes):
                next_cursor = cursor + block_size
                if block_size:
                    utilities[:, j] = blocks[j] @ beta[cursor:next_cursor]
                cursor = next_cursor
            shifted = utilities - utilities.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            logsum = utilities.max(axis=1) + np.log(
                np.exp(shifted).sum(axis=1)
            )
            nll = float(
                np.sum(logsum - np.sum(Y * utilities, axis=1))
            )
            return nll, probabilities

        def objective_and_gradient(beta):
            nll, probabilities = get_stats(beta)
            residual = probabilities - Y
            loss_gradient = np.zeros(K)
            cursor = 0
            for j, block_size in enumerate(block_sizes):
                next_cursor = cursor + block_size
                if block_size:
                    loss_gradient[cursor:next_cursor] = (
                        blocks[j].T @ residual[:, j]
                    )
                cursor = next_cursor
            penalty, penalty_gradient, _ = _squared_k_support_penalty(
                beta, max_selected
            )
            return (
                nll + gamma * penalty,
                loss_gradient + gamma * penalty_gradient,
            )

        initial_beta = (
            np.zeros(K)
            if initial_beta is None
            else np.asarray(initial_beta, dtype=float)
        )
        if len(initial_beta) != K:
            raise ValueError("initial_beta has the wrong dimension.")
        result = minimize(
            objective_and_gradient,
            initial_beta,
            jac=True,
            method="L-BFGS-B",
            tol=1e-10,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 500},
        )
        beta_value = np.asarray(result.x)
    stats["perspective_root_time_sec"] += time.time() - start

    penalty_value, _, selection_value = _squared_k_support_penalty(
        beta_value, max_selected
    )
    utilities = np.zeros((N, J))
    cursor = 0
    for j, block_size in enumerate(block_sizes):
        next_cursor = cursor + block_size
        if block_size:
            utilities[:, j] = blocks[j] @ beta_value[cursor:next_cursor]
        cursor = next_cursor
    shifted = utilities - utilities.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    residual = probabilities - Y

    gradient = np.zeros(K)
    cursor = 0
    for j, block_size in enumerate(block_sizes):
        for k in range(block_size):
            score = residual[:, j] @ blocks[j][:, k]
            gradient[cursor + k] = -(score ** 2) / (4 * gamma)
        cursor += block_size
    logsum = utilities.max(axis=1) + np.log(
        np.exp(shifted).sum(axis=1)
    )
    primal_value = float(
        np.sum(logsum - np.sum(Y * utilities, axis=1))
        + gamma * penalty_value
    )
    dual_value = float(
        -np.sum(xlogy(probabilities, probabilities))
        + gradient @ selection_value
    )
    scores = np.maximum(0.0, -gradient)
    intercept = float(dual_value - gradient @ selection_value)
    n_selected = min(max_selected, K)
    top_score_sum = (
        float(np.partition(scores, K - n_selected)[K - n_selected:].sum())
        if n_selected
        else 0.0
    )
    certificate_lower_bound = intercept - top_score_sum
    fixed_selection_gap = float(max(0.0, primal_value - dual_value))
    primal_dual_gap = float(
        max(0.0, primal_value - certificate_lower_bound)
    )
    solver_success = bool(
        max_selected == 0
        or result.success
        or primal_dual_gap <= 1e-7 * max(1.0, abs(primal_value))
    )
    diagnostics = {
        "solver_success": solver_success,
        "solver_status": "optimal" if solver_success else str(result.message),
        "primal_dual_gap": primal_dual_gap,
        "fixed_selection_primal_dual_gap": fixed_selection_gap,
        "certificate_lower_bound": certificate_lower_bound,
    }
    print(
        "  Perspective root solve: "
        f"LB={certificate_lower_bound:.4f}, primal={primal_value:.4f}, "
        f"gap={primal_dual_gap:.2e}."
    )
    return (
        selection_value,
        primal_value,
        dual_value,
        gradient,
        diagnostics,
    )


# ============================================================
# Residual-certificate bounds and safe screening
# ============================================================
def make_residual_certificate(selection, dual_value, value_gradient):
    """Return ``(intercept, scores)`` for a dual-feasible affine lower bound.

    Every primal probability vector yields the lower bound
    ``Z(s) >= intercept - scores @ s``, with nonnegative residual scores.
    """
    selection = np.asarray(selection, dtype=float)
    value_gradient = np.asarray(value_gradient, dtype=float)
    scores = np.maximum(0.0, -value_gradient)
    intercept = float(dual_value - value_gradient @ selection)
    return intercept, scores


def aggregate_cut_certificate(cuts, dual_weights):
    """Aggregate an OA-cut bundle using continuous-master dual weights.

    The cut multipliers sum to one by stationarity of the root-master
    epigraph variable. Their convex combination is therefore another globally
    valid residual certificate and captures the joint strength of the bundle.
    """
    weights = np.maximum(0.0, np.asarray(dual_weights, dtype=float).reshape(-1))
    if len(weights) != len(cuts):
        raise ValueError("One dual weight is required for each OA cut.")
    weight_sum = float(weights.sum())
    if weight_sum <= 1e-10:
        return None
    weights /= weight_sum

    certificates = [
        make_residual_certificate(selection, cut_value, gradient)
        for selection, cut_value, gradient in cuts
    ]
    intercept = float(sum(
        weight * certificate[0]
        for weight, certificate in zip(weights, certificates)
    ))
    scores = np.sum(
        [
            weight * certificate[1]
            for weight, certificate in zip(weights, certificates)
        ],
        axis=0,
    )
    return intercept, np.asarray(scores, dtype=float)


def certificate_node_bound(certificate, max_selected, forced_one=(), forced_zero=()):
    """Lower-bound a support-search node using one residual certificate.

    The bound minimizes the certificate over every support that includes
    ``forced_one``, excludes ``forced_zero``, and selects at most
    ``max_selected`` coefficients.
    """
    intercept, scores = certificate
    scores = np.asarray(scores, dtype=float)
    forced_one = np.asarray(sorted(set(forced_one)), dtype=int)
    forced_zero = np.asarray(sorted(set(forced_zero)), dtype=int)

    if np.intersect1d(forced_one, forced_zero).size:
        return np.inf
    if len(forced_one) > max_selected:
        return np.inf

    available_mask = np.ones(len(scores), dtype=bool)
    available_mask[forced_one] = False
    available_mask[forced_zero] = False
    remaining = min(max_selected - len(forced_one), int(available_mask.sum()))
    available_scores = scores[available_mask]
    if remaining > 0:
        top_sum = float(np.partition(available_scores, -remaining)[-remaining:].sum())
    else:
        top_sum = 0.0
    return float(intercept - scores[forced_one].sum() - top_sum)


def _top_sum_excluding_each(values, count):
    """For every entry, sum the ``count`` largest other entries in O(K log K)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if count <= 0 or n == 0:
        return np.zeros(n)
    if count >= n - 1:
        return values.sum() - values

    order = np.argsort(-values, kind="stable")
    top = order[:count]
    next_value = values[order[count]]
    top_sum = float(values[top].sum())
    result = np.full(n, top_sum)
    result[top] = top_sum - values[top] + next_value
    return result


def residual_screening_bounds(certificates, K, max_selected,
                              fixed_zero=(), fixed_one=()):
    """Compute bundle lower bounds for forcing each free indicator to zero/one.

    The returned arrays contain ``nan`` at indicators already fixed. For a free
    coefficient ``k``, ``force_one[k]`` lower-bounds all feasible supports with
    ``s[k] = 1`` and ``force_zero[k]`` lower-bounds all feasible supports with
    ``s[k] = 0``.
    """
    fixed_zero = set(map(int, fixed_zero))
    fixed_one = set(map(int, fixed_one))
    if fixed_zero & fixed_one:
        raise ValueError("An indicator cannot be fixed to both zero and one.")
    if len(fixed_one) > max_selected:
        raise ValueError("The number of forced-one indicators exceeds the budget.")

    free = np.array(
        [k for k in range(K) if k not in fixed_zero and k not in fixed_one],
        dtype=int,
    )
    force_zero = np.full(K, np.nan)
    force_one = np.full(K, np.nan)
    if not certificates or free.size == 0:
        return force_zero, force_one

    budget = max_selected - len(fixed_one)
    fixed_one_idx = np.asarray(sorted(fixed_one), dtype=int)
    for intercept, scores in certificates:
        scores = np.asarray(scores, dtype=float)
        if len(scores) != K:
            raise ValueError("Residual certificate has the wrong dimension.")
        base = float(intercept - scores[fixed_one_idx].sum())
        free_scores = scores[free]

        # Force k=0: spend the remaining budget on the largest other scores.
        zero_top = _top_sum_excluding_each(free_scores, budget)
        zero_bounds = base - zero_top

        # Force k=1: pay q_k and allocate the remaining budget elsewhere.
        if budget <= 0:
            one_bounds = np.full(len(free), np.inf)
        else:
            one_top = _top_sum_excluding_each(free_scores, budget - 1)
            one_bounds = base - free_scores - one_top

        current_zero = force_zero[free]
        current_one = force_one[free]
        force_zero[free] = np.where(
            np.isnan(current_zero), zero_bounds, np.maximum(current_zero, zero_bounds)
        )
        force_one[free] = np.where(
            np.isnan(current_one), one_bounds, np.maximum(current_one, one_bounds)
        )

    return force_zero, force_one


def apply_safe_screening(certificates, K, max_selected, incumbent_value,
                         incumbent_selection, fixed_zero, fixed_one,
                         abs_tolerance=1e-7, rel_tolerance=1e-9):
    """Apply globally safe residual screening until no additional fixing occurs."""
    fixed_zero = set(map(int, fixed_zero))
    fixed_one = set(map(int, fixed_one))
    incumbent_selection = np.asarray(incumbent_selection, dtype=float)
    margin = abs_tolerance + rel_tolerance * max(1.0, abs(float(incumbent_value)))
    added_zero = set()
    added_one = set()
    numerical_conflicts = 0

    while True:
        force_zero_bound, force_one_bound = residual_screening_bounds(
            certificates,
            K,
            max_selected,
            fixed_zero=fixed_zero,
            fixed_one=fixed_one,
        )
        free = [
            k for k in range(K)
            if k not in fixed_zero and k not in fixed_one
        ]
        to_zero = {
            k for k in free
            if force_one_bound[k] > incumbent_value + margin
        }
        to_one = {
            k for k in free
            if force_zero_bound[k] > incumbent_value + margin
        }

        conflicts = to_zero & to_one
        numerical_conflicts += len(conflicts)
        to_zero -= conflicts
        to_one -= conflicts

        # A mathematically valid fixing must agree with every incumbent no worse
        # than the bound threshold. Skip inconsistent numerical certificates.
        inconsistent_zero = {k for k in to_zero if incumbent_selection[k] > 0.5}
        inconsistent_one = {k for k in to_one if incumbent_selection[k] <= 0.5}
        numerical_conflicts += len(inconsistent_zero) + len(inconsistent_one)
        to_zero -= inconsistent_zero
        to_one -= inconsistent_one

        if not to_zero and not to_one:
            break
        fixed_zero.update(to_zero)
        fixed_one.update(to_one)
        added_zero.update(to_zero)
        added_one.update(to_one)

    return fixed_zero, fixed_one, added_zero, added_one, numerical_conflicts


# ============================================================
# Solver configuration for the outer-approximation algorithm. The defaults are
# the paper method; additional switches retain diagnostic experiments.
# ============================================================
DEFAULT_SOLVER_CONFIG = {
    "use_trust_region": True,     # trust-region constraint around the incumbent (paper Eq. 11)
    "use_no_good_cuts": True,     # no-good cuts forbidding revisited supports (paper Eq. 12)
    "use_safe_screening": False,  # optional residual-certificate indicator fixing
    "use_bundle_screening": False,  # optional restricted full-bundle diagnostic
    "bundle_screening_frequency": 5,
    "bundle_screening_integral": False,
    "use_perspective_root": True,
    "use_fractional_root_cuts": False,  # optional Kelley fallback/diagnostic
    "max_fractional_root_cuts": 0,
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
# Relaxed and integer masters with outer-approximation cuts
# ============================================================
def solve_fractional_master(cuts, K, M, fixed_zero, fixed_one, stats):
    """Solve the continuous OA master used for root perspective separation."""
    s = cp.Variable(K)
    eta = cp.Variable()
    constraints = [s >= 0, s <= 1, cp.sum(s) <= M]
    if fixed_zero:
        constraints.append(s[sorted(fixed_zero)] == 0)
    if fixed_one:
        constraints.append(s[sorted(fixed_one)] == 1)
    cut_constraints = []
    for s_prev, objective_prev, gradient_prev in cuts:
        cut_constraint = (
            eta >= objective_prev + gradient_prev @ (s - s_prev)
        )
        constraints.append(cut_constraint)
        cut_constraints.append(cut_constraint)

    prob = cp.Problem(cp.Minimize(eta), constraints)
    stats["n_root_master_solves"] += 1
    try:
        prob.solve(
            solver=cp.GUROBI,
            verbose=False,
            reoptimize=True,
            Threads=1,
        )
    except Exception as exc:
        print("Root Master Warning: GUROBI solve failed with", repr(exc))
        return None, None, "solver_error", None

    if prob.status in ["optimal", "optimal_inaccurate"]:
        dual_weights = [
            float(np.asarray(constraint.dual_value).reshape(-1)[0])
            for constraint in cut_constraints
        ]
        bundle_certificate = aggregate_cut_certificate(cuts, dual_weights)
        return (
            np.clip(np.asarray(s.value).reshape(-1), 0.0, 1.0),
            prob.value,
            prob.status,
            bundle_certificate,
        )
    return None, None, prob.status, None


def solve_opposite_assignment_bounds(cuts, K, M, incumbent_selection,
                                     fixed_zero, fixed_one, stats,
                                     integral=False):
    """Lower-bound the best solution with each free indicator flipped.

    Each bound is the continuous OA master restricted to the assignment
    opposite the incumbent. A parameterized LP reuses the same cut bundle for
    all free indicators.
    """
    s = cp.Variable(K, boolean=integral)
    eta = cp.Variable()
    lower = cp.Parameter(K)
    upper = cp.Parameter(K)
    constraints = [s >= lower, s <= upper, cp.sum(s) <= M]
    for s_prev, objective_prev, gradient_prev in cuts:
        constraints.append(
            eta >= objective_prev + gradient_prev @ (s - s_prev)
        )
    problem = cp.Problem(cp.Minimize(eta), constraints)

    base_lower = np.zeros(K)
    base_upper = np.ones(K)
    if fixed_zero:
        base_upper[sorted(fixed_zero)] = 0
    if fixed_one:
        base_lower[sorted(fixed_one)] = 1

    incumbent_selection = np.asarray(incumbent_selection, dtype=float)
    opposite_bounds = np.full(K, np.nan)
    free = [
        k for k in range(K)
        if k not in fixed_zero and k not in fixed_one
    ]
    for k in free:
        candidate_lower = base_lower.copy()
        candidate_upper = base_upper.copy()
        if incumbent_selection[k] > 0.5:
            candidate_upper[k] = 0
        else:
            candidate_lower[k] = 1
        lower.value = candidate_lower
        upper.value = candidate_upper
        stats["n_bundle_screening_solves"] += 1
        try:
            problem.solve(
                solver=cp.GUROBI,
                verbose=False,
                reoptimize=True,
                warm_start=True,
                Threads=1,
            )
        except Exception as exc:
            print("Bundle Screening Warning: GUROBI solve failed with", repr(exc))
            continue

        if problem.status == "optimal":
            opposite_bounds[k] = float(problem.value)
        elif problem.status == "infeasible":
            opposite_bounds[k] = np.inf

    return opposite_bounds


def solve_master(cuts, K, M, s_center, radius, rejected_supports,
                 fixed_zero, fixed_one, config, stats, force_global=False):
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
        if fixed_zero:
            constraints.append(s[sorted(fixed_zero)] == 0)
        if fixed_one:
            constraints.append(s[sorted(fixed_one)] == 1)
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
    certificates = []
    excluded_supports = []
    excluded_support_keys = set()
    fixed_zero = set()
    fixed_one = set()
    best_Z = np.inf # Initialized to infinity for minimization
    best_s = s.copy()
    best_beta = None
    radius = 4

    stats = {
        "n_master_solves": 0,
        "n_root_master_solves": 0,
        "n_perspective_root_solves": 0,
        "n_root_rounding_solves": 0,
        "n_primal_solves": 0,
        "n_fractional_primal_solves": 0,
        "n_oa_cuts": 0,
        "n_fractional_cuts": 0,
        "n_bundle_certificates": 0,
        "n_unique_supports": 0,
        "n_repeated_supports": 0,
        "n_rejected_supports": 0,
        "n_no_good_cuts": 0,
        "n_screening_rounds": 0,
        "n_screened_zero": 0,
        "n_screened_one": 0,
        "n_screening_conflicts": 0,
        "screening_time_sec": 0.0,
        "n_bundle_screening_rounds": 0,
        "n_bundle_screening_solves": 0,
        "bundle_screening_time_sec": 0.0,
        "perspective_root_time_sec": 0.0,
        "perspective_root_primal": None,
        "perspective_root_gap": None,
        "perspective_root_fixed_s_gap": None,
        "remaining_binary_variables": K,
        "root_lower_bound": None,
        "optimality_gap": None,
        "global_lower_bound": None,
        "n_global_master_checks": 0,
        "max_inner_primal_dual_gap": 0.0,
        "n_inner_solver_warnings": 0,
        "n_iterations": 0,
        "status": "max_iter",
    }
    seen_supports = set()

    def add_cut_and_certificate(selection, cut_value, value_gradient,
                                fractional=False):
        cuts.append((
            np.asarray(selection, dtype=float).copy(),
            float(cut_value),
            np.asarray(value_gradient, dtype=float).copy(),
        ))
        certificates.append(
            make_residual_certificate(selection, cut_value, value_gradient)
        )
        stats["n_oa_cuts"] = len(cuts)
        if fractional:
            stats["n_fractional_cuts"] += 1

    def screen_with_certificates():
        nonlocal fixed_zero, fixed_one
        if not config["use_safe_screening"] or not certificates:
            return
        screening_start = time.time()
        stats["n_screening_rounds"] += 1
        (
            fixed_zero,
            fixed_one,
            added_zero,
            added_one,
            conflicts,
        ) = apply_safe_screening(
            certificates,
            K,
            M,
            best_Z,
            best_s,
            fixed_zero,
            fixed_one,
        )
        stats["screening_time_sec"] += time.time() - screening_start
        stats["n_screened_zero"] = len(fixed_zero)
        stats["n_screened_one"] = len(fixed_one)
        stats["n_screening_conflicts"] += conflicts
        stats["remaining_binary_variables"] = K - len(fixed_zero) - len(fixed_one)
        if added_zero or added_one:
            print(
                "  Safe screening: "
                f"+{len(added_zero)} fixed zero, +{len(added_one)} fixed one "
                f"({stats['remaining_binary_variables']} binary variables remain)."
            )
        if conflicts:
            print(
                "  Safe screening warning: skipped "
                f"{conflicts} numerically inconsistent fixing(s)."
            )

    def screen_with_bundle_master():
        nonlocal fixed_zero, fixed_one
        if (
            not config["use_safe_screening"]
            or not config["use_bundle_screening"]
            or not cuts
        ):
            return
        screening_start = time.time()
        stats["n_bundle_screening_rounds"] += 1
        opposite_bounds = solve_opposite_assignment_bounds(
            cuts,
            K,
            M,
            best_s,
            fixed_zero,
            fixed_one,
            stats,
            integral=config["bundle_screening_integral"],
        )
        margin = 1e-7 + 1e-9 * max(1.0, abs(float(best_Z)))
        free = [
            k for k in range(K)
            if k not in fixed_zero and k not in fixed_one
        ]
        added_zero = {
            k for k in free
            if best_s[k] <= 0.5 and opposite_bounds[k] > best_Z + margin
        }
        added_one = {
            k for k in free
            if best_s[k] > 0.5 and opposite_bounds[k] > best_Z + margin
        }
        fixed_zero.update(added_zero)
        fixed_one.update(added_one)
        stats["bundle_screening_time_sec"] += time.time() - screening_start
        stats["n_screened_zero"] = len(fixed_zero)
        stats["n_screened_one"] = len(fixed_one)
        stats["remaining_binary_variables"] = K - len(fixed_zero) - len(fixed_one)
        if added_zero or added_one:
            print(
                "  Bundle screening: "
                f"+{len(added_zero)} fixed zero, +{len(added_one)} fixed one "
                f"({stats['remaining_binary_variables']} binary variables remain)."
            )

    def strengthen_perspective_root():
        nonlocal best_Z, best_s, best_beta, radius
        if not config["use_perspective_root"]:
            return True
        initial_beta = np.zeros(K)
        initial_beta[np.flatnonzero(s > 0.5)] = beta_a
        (
            s_root,
            root_primal,
            root_dual,
            root_gradient,
            root_diag,
        ) = solve_perspective_relaxation(
            X, Y, M, gamma, stats, initial_beta=initial_beta
        )
        if s_root is None:
            print(
                "  Perspective root strengthening stopped "
                f"({root_diag['solver_status']})."
            )
            return False

        stats["perspective_root_primal"] = root_primal
        stats["perspective_root_gap"] = root_diag["primal_dual_gap"]
        stats["perspective_root_fixed_s_gap"] = (
            root_diag["fixed_selection_primal_dual_gap"]
        )
        root_certificate = make_residual_certificate(
            s_root, root_dual, root_gradient
        )
        stats["root_lower_bound"] = certificate_node_bound(
            root_certificate,
            M,
            forced_one=fixed_one,
            forced_zero=fixed_zero,
        )
        add_cut_and_certificate(
            s_root,
            root_dual,
            root_gradient,
            fractional=True,
        )

        rounded = np.zeros(K)
        if fixed_one:
            rounded[sorted(fixed_one)] = 1
        slots = M - len(fixed_one)
        if slots > 0:
            candidates = [
                k for k in np.argsort(-s_root)
                if k not in fixed_zero and k not in fixed_one
            ]
            rounded[candidates[:slots]] = 1
        rounded_key = tuple(np.flatnonzero(rounded > 0.5))
        current_key = tuple(np.flatnonzero(s > 0.5))
        if rounded_key != current_key:
            (
                rounded_beta,
                rounded_primal,
                rounded_dual,
                rounded_gradient,
                rounded_diag,
            ) = solve_primal(X, Y, rounded, gamma)
            stats["n_primal_solves"] += 1
            stats["n_root_rounding_solves"] += 1
            stats["max_inner_primal_dual_gap"] = max(
                stats["max_inner_primal_dual_gap"],
                rounded_diag["primal_dual_gap"],
            )
            if not rounded_diag["solver_success"]:
                stats["n_inner_solver_warnings"] += 1
            add_cut_and_certificate(
                rounded, rounded_dual, rounded_gradient
            )
            seen_supports.add(rounded_key)
            stats["n_unique_supports"] = len(seen_supports)
            if config["use_no_good_cuts"] and rounded_key not in excluded_support_keys:
                excluded_supports.append(rounded.copy())
                excluded_support_keys.add(rounded_key)
                stats["n_no_good_cuts"] = len(excluded_supports)
            if rounded_primal < best_Z - 1e-4:
                print(
                    "  [Root rounding improvement] "
                    f"New Z: {rounded_primal:.4f} < Best Z: {best_Z:.4f}"
                )
                best_Z = rounded_primal
                best_s = rounded.copy()
                best_beta = rounded_beta.copy()
                if config["use_trust_region"]:
                    radius = 2

        screen_with_certificates()
        return True

    def strengthen_fractional_root():
        if not config["use_fractional_root_cuts"]:
            return True
        max_rounds = int(config["max_fractional_root_cuts"])
        for root_round in range(max_rounds):
            (
                s_frac,
                eta_frac,
                root_status,
                bundle_certificate,
            ) = solve_fractional_master(
                cuts, K, M, fixed_zero, fixed_one, stats
            )
            if s_frac is None:
                print(f"  Root strengthening stopped ({root_status}).")
                return False
            if root_status == "optimal":
                stats["root_lower_bound"] = float(eta_frac)
            if bundle_certificate is not None:
                certificates.append(bundle_certificate)
                stats["n_bundle_certificates"] += 1
                screen_with_certificates()

            (
                _,
                fractional_primal,
                fractional_cut_value,
                fractional_gradient,
                fractional_diag,
            ) = solve_primal(X, Y, s_frac, gamma)
            stats["n_primal_solves"] += 1
            stats["n_fractional_primal_solves"] += 1
            stats["max_inner_primal_dual_gap"] = max(
                stats["max_inner_primal_dual_gap"],
                fractional_diag["primal_dual_gap"],
            )
            if not fractional_diag["solver_success"]:
                stats["n_inner_solver_warnings"] += 1

            violation = float(fractional_cut_value - eta_frac)
            print(
                f"  Fractional root round {root_round + 1}: "
                f"LB={eta_frac:.4f}, Z={fractional_primal:.4f}, "
                f"cut violation={violation:.4f}."
            )
            if violation <= tolerance:
                return True

            add_cut_and_certificate(
                s_frac,
                fractional_cut_value,
                fractional_gradient,
                fractional=True,
            )
            screen_with_certificates()
        return True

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

        add_cut_and_certificate(s, cut_value, value_gradient)
        screen_with_certificates()

        if p == 0:
            if config["use_perspective_root"]:
                strengthen_perspective_root()
            else:
                strengthen_fractional_root()
            screen_with_bundle_master()
        else:
            screening_frequency = int(config["bundle_screening_frequency"])
            if screening_frequency <= 0:
                raise ValueError("bundle_screening_frequency must be positive.")
            if (p + 1) % screening_frequency == 0:
                screen_with_bundle_master()

        s_new, eta_new, master_status, master_is_global = solve_master(
            cuts, K, M, best_s, radius, excluded_supports,
            fixed_zero, fixed_one, config, stats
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
                cuts, K, M, best_s, K, excluded_supports,
                fixed_zero, fixed_one, config, stats,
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
            cuts, K, M, best_s, K, excluded_supports,
            fixed_zero, fixed_one, config, stats,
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
