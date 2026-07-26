"""Shared building blocks for the sparse DCM experiment package.

This module is the single, dataset-agnostic home for two things that every
estimation script in the pipeline needs:

1. ``build_feature_tensor`` -- turn a dataframe plus a model specification into
   the per-alternative feature tensor ``X``, the one-hot choice matrix ``Y`` and
   the flat, ordered list of parameter names that indexes the coefficient vector
   and the binary support vector ``s``.

2. A canonical *result schema* so that every method (oracle, full MNL, lasso,
   big-M, sparse DCM and its ablations) writes one CSV row per run with the same
   columns, on synthetic and real data alike.

The defaults reproduce the historical Swissmetro behaviour exactly (choice
column ``CHOICE``, ``TRAIN`` as the reference alternative), so existing scripts
can migrate to this module without changing any numbers.

A *model specification* is a dict shaped like::

    {
        'SocialDemo': ['GROUP_2', 'FIRST'],   # shared, added to every non-reference mode
        'TRAIN':      ['TRAIN_TT', 'TRAIN_CO', 'TRAIN_HE'],
        'SM':         ['SM_TT', 'SM_CO'],
        'CAR':        ['CAR_TT', 'CAR_CO'],
    }

The alternative keys are taken in insertion order; the integer choice value
``c`` (1-indexed) maps to the ``c``-th alternative key. The reference
alternative receives no ASC and no socio-demographic terms.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import pandas as pd


# ============================================================
# Model specification helpers
# ============================================================
SOCIAL_DEMO_KEY = "SocialDemo"


def get_modes(model_spec):
    """Return the ordered list of alternative names (spec keys minus SocialDemo)."""
    return [k for k in model_spec.keys() if k != SOCIAL_DEMO_KEY]


def get_param_names(model_spec, reference_mode=None):
    """Return the flat, ordered parameter-name list implied by ``model_spec``.

    This is the column order used everywhere else: per non-reference mode
    ``[ASC_<mode>, B_<feature>_<mode>..., B_<social>_<mode>...]`` and, for the
    reference mode, ``[B_<feature>_<mode>...]`` only.
    """
    modes = get_modes(model_spec)
    reference_mode = modes[0] if reference_mode is None else reference_mode
    social_vars = model_spec.get(SOCIAL_DEMO_KEY, [])

    param_names = []
    for mode in modes:
        is_reference = mode == reference_mode
        if not is_reference:
            param_names.append(f"ASC_{mode}")
        for feature in model_spec.get(mode, []):
            param_names.append(f"B_{feature}_{mode}")
        if not is_reference:
            for s_var in social_vars:
                param_names.append(f"B_{s_var}_{mode}")
    return param_names


# ============================================================
# Feature tensor
# ============================================================
def build_feature_tensor(df, model_spec, choice_col="CHOICE", reference_mode=None,
                         return_offsets=False):
    """Build the per-alternative feature tensor for an MNL.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per observation. Must contain ``choice_col`` (integer choices in
        ``1..J``) and every feature column referenced by ``model_spec``.
    model_spec : dict
        See the module docstring.
    choice_col : str, default ``"CHOICE"``
        Name of the integer choice column.
    reference_mode : str, optional
        Alternative used as the reference (no ASC, no socio-demographics).
        Defaults to the first alternative key in ``model_spec``.
    return_offsets : bool, default ``False``
        If True, also return ``offsets``: a list of ``(start, stop)`` index pairs
        into the flat parameter vector, one per alternative. Useful for solvers
        that slice the coefficient vector per mode.

    Returns
    -------
    X : OrderedDict[int, np.ndarray]
        ``X[j]`` has shape ``(N, K_j)`` for alternative ``j`` (0-indexed).
    Y : np.ndarray
        One-hot choice matrix of shape ``(N, J)``.
    param_names : list[str]
        Flat parameter names, length ``K = sum_j K_j``, matching column order.
    offsets : list[tuple[int, int]]
        Only when ``return_offsets`` is True.
    """
    modes = get_modes(model_spec)
    reference_mode = modes[0] if reference_mode is None else reference_mode
    if reference_mode not in modes:
        raise ValueError(f"reference_mode={reference_mode!r} is not one of the modes {modes}.")
    social_vars = model_spec.get(SOCIAL_DEMO_KEY, [])

    N = len(df)
    J = len(modes)

    if choice_col not in df.columns:
        raise KeyError(f"Choice column {choice_col!r} not found in dataframe columns.")
    choices = df[choice_col].to_numpy()
    if choices.min() < 1 or choices.max() > J:
        raise ValueError(
            f"Choice values must lie in 1..{J} for {J} alternatives; "
            f"found range {choices.min()}..{choices.max()}."
        )
    Y = np.zeros((N, J))
    Y[np.arange(N), choices.astype(int) - 1] = 1

    X = OrderedDict()
    param_names = []
    offsets = []
    cursor = 0
    for j, mode in enumerate(modes):
        is_reference = mode == reference_mode
        cols = []
        if not is_reference:
            cols.append(np.ones(N))
            param_names.append(f"ASC_{mode}")
        for feature in model_spec.get(mode, []):
            if feature not in df.columns:
                raise KeyError(f"Feature {feature!r} for mode {mode!r} not found in dataframe.")
            cols.append(df[feature].to_numpy(dtype=float))
            param_names.append(f"B_{feature}_{mode}")
        if not is_reference:
            for s_var in social_vars:
                if s_var not in df.columns:
                    raise KeyError(f"SocialDemo feature {s_var!r} not found in dataframe.")
                cols.append(df[s_var].to_numpy(dtype=float))
                param_names.append(f"B_{s_var}_{mode}")
        X[j] = np.column_stack(cols)
        offsets.append((cursor, cursor + X[j].shape[1]))
        cursor += X[j].shape[1]

    if return_offsets:
        return X, Y, param_names, offsets
    return X, Y, param_names


# ============================================================
# MNL evaluation (canonical, used by every method)
# ============================================================
def mnl_probabilities(beta, X):
    """Return choice probabilities ``P`` (N, J), utilities ``V`` and the logsum."""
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
    """Sum of the negative log-likelihood over all observations."""
    _, V, logsum = mnl_probabilities(beta, X)
    return float(np.sum(logsum - np.sum(Y * V, axis=1)))


def evaluate_predictions(df, model_spec, param_names, beta_vector,
                         choice_col="CHOICE", reference_mode=None):
    """Out-of-sample metrics for a fitted coefficient vector.

    Returns a dict with prediction ``accuracy``, total ``log_likelihood`` (the
    real, positive-probability log-likelihood, i.e. the *negative* NLL) and
    ``num_obs``. ``param_names`` is validated against the tensor ordering to
    guard against silent feature-order mismatches.
    """
    X, Y, param_names_eval = build_feature_tensor(
        df, model_spec, choice_col=choice_col, reference_mode=reference_mode
    )
    if list(param_names_eval) != list(param_names):
        raise ValueError("Parameter ordering mismatch during prediction.")

    P, _, _ = mnl_probabilities(np.asarray(beta_vector, dtype=float), X)
    actual_choice = df[choice_col].to_numpy().astype(int)
    predicted_choice = np.argmax(P, axis=1) + 1
    accuracy = float(np.mean(predicted_choice == actual_choice))
    chosen_prob = P[np.arange(len(df)), actual_choice - 1]
    log_likelihood = float(np.sum(np.log(chosen_prob + 1e-12)))
    return {"accuracy": accuracy, "log_likelihood": log_likelihood, "num_obs": int(len(df))}


# ============================================================
# Support-recovery metrics (feed the result schema)
# ============================================================
def support_metrics(selected_params, true_params):
    """Precision / recall / F1 / exact-recovery for a selected support set.

    Both arguments are iterables of parameter names (or any hashable id). Exact
    recovery is 1 when the selected set equals the true set, else 0.
    """
    pred_set, true_set = set(selected_params), set(true_params)
    tp = len(pred_set & true_set)
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    exact = int(pred_set == true_set)
    return {
        "support_precision": round(precision, 4),
        "support_recall": round(recall, 4),
        "support_f1": round(f1, 4),
        "exact_recovery": exact,
        "selected_support_size": len(pred_set),
    }


def active_coefficient_rmse(beta_true, beta_est, true_active_indices):
    """RMSE between estimated and true coefficients on the true active support.

    ``true_active_indices`` indexes the flat parameter vector. Returns ``nan``
    when the true support is empty.
    """
    idx = np.asarray(list(true_active_indices), dtype=int)
    if idx.size == 0:
        return float("nan")
    diff = np.asarray(beta_est, dtype=float)[idx] - np.asarray(beta_true, dtype=float)[idx]
    return float(np.sqrt(np.mean(diff ** 2)))


# ============================================================
# Canonical result schema
# ============================================================
# One row per (dataset/scenario, method, seed). Every estimation script should
# emit rows with exactly these fields so tables and figures regenerate uniformly.
RESULT_SCHEMA_FIELDS = [
    # --- identification -------------------------------------------------
    "dataset",              # 'synthetic' | 'swissmetro' | 'london_lpmc' | 'nhts_trip_purpose'
    "scenario_id",          # free-form id tying a row back to its data file / grid cell
    "method",               # 'Oracle' | 'MNL' | 'L1-Lasso' | 'BigM-MINLP' | 'Sparse-DCM' | ablation label
    "seed",
    # --- scenario settings (synthetic; None/blank on real data) ---------
    "n_train", "n_val", "n_test",
    "num_alternatives",     # J
    "num_candidates",       # K (flat parameter count)
    "true_support_size",    # s0
    "feature_correlation",  # rho
    "signal_scale",         # 'weak' | 'medium' | 'strong'
    # --- method settings ------------------------------------------------
    "target_support_size",  # M requested (sparse DCM / big-M); selected support for lasso
    "gamma",                # ridge weight
    "penalty_lambda",       # lasso penalty (None otherwise)
    "time_limit_sec",
    # --- statistical metrics --------------------------------------------
    "train_log_likelihood", "val_log_likelihood", "test_log_likelihood",
    "train_accuracy", "val_accuracy", "test_accuracy",
    "support_precision", "support_recall", "support_f1",
    "exact_recovery", "coef_rmse", "selected_support_size",
    "z_est", "z_true",
    # --- computational metrics ------------------------------------------
    "runtime_sec",
    "n_master_solves", "n_root_master_solves",
    "n_perspective_root_solves", "n_root_rounding_solves",
    "n_primal_solves", "n_fractional_primal_solves",
    "n_oa_cuts", "n_fractional_cuts", "n_bundle_certificates",
    "n_screening_rounds", "n_screened_zero", "n_screened_one",
    "n_screening_conflicts", "screening_time_sec",
    "n_bundle_screening_rounds", "n_bundle_screening_solves",
    "bundle_screening_time_sec",
    "perspective_root_time_sec", "perspective_root_primal",
    "perspective_root_gap", "perspective_root_fixed_s_gap",
    "remaining_binary_variables", "root_lower_bound",
    "optimality_gap", "global_lower_bound", "n_global_master_checks",
    "max_inner_primal_dual_gap", "n_inner_solver_warnings",
    "status",               # solver / run status string
    "timeout",              # 1 if the run hit its time limit, else 0
    # --- free text ------------------------------------------------------
    "selected_params",      # ';'-joined selected parameter names
    "notes",
]


def make_result_row(**kwargs):
    """Build one schema-conformant result row.

    Unknown keys raise (typo protection); missing keys default to ``None`` so a
    method only needs to fill the fields it actually measures.
    """
    unknown = set(kwargs) - set(RESULT_SCHEMA_FIELDS)
    if unknown:
        raise KeyError(f"Unknown result fields {sorted(unknown)}; "
                       f"valid fields are {RESULT_SCHEMA_FIELDS}.")
    row = OrderedDict((field, None) for field in RESULT_SCHEMA_FIELDS)
    # Join list-valued selected_params for CSV friendliness.
    if isinstance(kwargs.get("selected_params"), (list, tuple, set)):
        kwargs["selected_params"] = ";".join(map(str, sorted(kwargs["selected_params"])))
    row.update(kwargs)
    return row


def results_to_dataframe(rows):
    """Return a DataFrame with the canonical column order from a list of rows."""
    return pd.DataFrame(list(rows), columns=RESULT_SCHEMA_FIELDS)


def write_results(rows, path, append=False):
    """Write result rows to ``path`` as CSV with the canonical column order.

    When ``append`` is True and ``path`` already exists, rows are appended
    without a duplicate header; the existing header is checked for consistency.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df = results_to_dataframe(rows)
    if append and os.path.exists(path):
        existing_cols = list(pd.read_csv(path, nrows=0).columns)
        if existing_cols != RESULT_SCHEMA_FIELDS:
            raise ValueError(
                f"Existing file {path} has an incompatible schema; "
                f"refusing to append.\nexpected={RESULT_SCHEMA_FIELDS}\nfound={existing_cols}"
            )
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)
    return path
