"""Runner for the pure synthetic DCM grid.

Reads a manifest produced by ``D01_generate_pure_synthetic_dcm.py``, and for
every scenario:

1. Builds a stratified train / validation / test split.
2. Runs each method:
     * ``Oracle``     -- MNL fit on the true support (upper benchmark).
     * ``MNL``        -- full, non-sparse MNL (when ``K`` is not too large).
     * ``L1-Lasso``   -- L1-penalised MNL, penalty tuned on validation LL,
                         refit unpenalised on the selected support.
     * ``Sparse-DCM`` -- the proposed exact method, cardinality tuned on
                         validation LL, refit unpenalised on the support.
     * ``BigM-MINLP`` -- exact big-M baseline (small scenarios only, time-limited).
3. Scores statistical + support-recovery metrics against the known ground truth
   and appends one canonical schema row per (scenario, method) to the results CSV.

The runner is resumable: rows already present in the output CSV for a given
``(scenario_id, method)`` are skipped unless ``--overwrite`` is passed.

Usage
-----
    python D02_run_synthetic_grid.py --manifest synthetic_data/manifest.csv \
        --out ../outputs/synthetic/synthetic_results.csv
"""

from __future__ import annotations

import argparse
import os
import pickle as pkl
import time

import numpy as np
import pandas as pd

import D00_common as C
from B01_lasso_baseline import (
    get_active_indices,
    refit_mnl_on_support,
    solve_mnl_lasso,
)
from B02_sparse_DCM_outer_approximation import sparse_dcm_solver
from B03_big_M_baseline import solve_dcm_big_m


# Cardinality candidates for Sparse-DCM tuning. The grid is fixed in advance and
# includes the synthetic true-support levels plus nearby misspecified values.
DEFAULT_SUPPORT_CANDIDATES = [3, 5, 8, 10, 12, 16, 20, 30, 50]
# Penalty grid for the Lasso path.
DEFAULT_LASSO_LAMBDAS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]

# The trust-region ablation changes only the trust-region switch. Perspective
# strengthening and no-good cuts remain active in both variants.
ABLATION_VARIANTS = [
    (
        "SDCM (no TR)",
        dict(
            use_trust_region=False,
            use_no_good_cuts=True,
            use_perspective_root=True,
        ),
    ),
    ("SDCM", None),
]


# ============================================================
# Splitting
# ============================================================
def stratified_split(df, seed, frac_train=0.5, frac_val=0.2, choice_col="CHOICE"):
    """Stratified train/validation/test split (the remainder is the test set)."""
    rng = np.random.default_rng(seed)
    role = pd.Series(index=df.index, dtype=object)
    for choice_value in sorted(df[choice_col].unique()):
        idx = df.index[df[choice_col] == choice_value].to_numpy()
        idx = rng.permutation(idx)
        n = len(idx)
        n_train = int(round(frac_train * n))
        n_val = int(round(frac_val * n))
        role.loc[idx[:n_train]] = "train"
        role.loc[idx[n_train:n_train + n_val]] = "validation"
        role.loc[idx[n_train + n_val:]] = "test"
    return (
        df.loc[role == "train"].reset_index(drop=True),
        df.loc[role == "validation"].reset_index(drop=True),
        df.loc[role == "test"].reset_index(drop=True),
    )


# ============================================================
# Scenario context (truth + tensors)
# ============================================================
def load_scenario(manifest_row):
    df = pd.read_csv(manifest_row["data_path"])
    spec = pkl.load(open(manifest_row["spec_path"], "rb"))
    beta_true_df = pd.read_csv(manifest_row["beta_path"])
    param_names = C.get_param_names(spec)
    # Align the true beta vector to canonical parameter order.
    beta_map = dict(zip(beta_true_df["beta_names"], beta_true_df["beta_values"]))
    beta_true = np.array([beta_map.get(n, 0.0) for n in param_names], dtype=float)
    true_active_idx = np.where(np.abs(beta_true) > 1e-12)[0]
    true_params = [param_names[i] for i in true_active_idx]
    return df, spec, param_names, beta_true, true_active_idx, true_params


def base_row(manifest_row, splits, method):
    """Fill the scenario/identification fields shared by every method row."""
    train_df, val_df, test_df = splits
    return dict(
        dataset="synthetic",
        scenario_id=manifest_row["scenario_id"],
        method=method,
        seed=int(manifest_row["seed"]),
        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),
        num_alternatives=int(manifest_row["num_alternatives"]),
        num_candidates=int(manifest_row["num_candidates"]),
        true_support_size=int(manifest_row["true_support_size"]),
        feature_correlation=float(manifest_row["feature_correlation"]),
        signal_scale=manifest_row["signal_scale"],
    )


def score_support(beta_full, param_names, true_params, beta_true, true_active_idx):
    """Support-recovery metrics + coefficient RMSE for a fitted full-length beta."""
    selected_idx = get_active_indices(beta_full, threshold=1e-6)
    selected_params = [param_names[i] for i in selected_idx]
    metrics = C.support_metrics(selected_params, true_params)
    metrics["coef_rmse"] = C.active_coefficient_rmse(beta_true, beta_full, true_active_idx)
    metrics["selected_params"] = selected_params
    return metrics


def add_prediction_metrics(row, df_splits, spec, param_names, beta_full):
    train_df, val_df, test_df = df_splits
    for tag, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        m = C.evaluate_predictions(frame, spec, param_names, beta_full)
        row[f"{tag}_log_likelihood"] = m["log_likelihood"]
        row[f"{tag}_accuracy"] = m["accuracy"]
    return row


# ============================================================
# Individual methods
# ============================================================
def run_oracle(manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params):
    train_df, _, _ = splits
    X_tr, Y_tr, _ = C.build_feature_tensor(train_df, spec)
    t = time.time()
    beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, true_active_idx, np.zeros(len(param_names)), len(param_names))
    runtime = time.time() - t

    row = base_row(manifest_row, splits, "Oracle")
    row.update(score_support(beta_full, param_names, true_params, beta_true, true_active_idx))
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    row.update(target_support_size=len(true_active_idx), runtime_sec=round(runtime, 4), status="ok")
    return C.make_result_row(**row)


def run_full_mnl(manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params, max_k):
    K = len(param_names)
    if K > max_k:
        return None
    train_df, _, _ = splits
    X_tr, Y_tr, _ = C.build_feature_tensor(train_df, spec)
    all_idx = np.arange(K)
    t = time.time()
    beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, all_idx, np.zeros(K), K)
    runtime = time.time() - t

    row = base_row(manifest_row, splits, "MNL")
    row.update(score_support(beta_full, param_names, true_params, beta_true, true_active_idx))
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    row.update(target_support_size=K, runtime_sec=round(runtime, 4), status="ok")
    return C.make_result_row(**row)


def _tune_by_validation(candidates, fit_support_fn, splits, spec, param_names):
    """Generic validation tuner: pick the candidate with the highest validation LL.

    ``fit_support_fn(candidate)`` returns ``(beta_full, support_size, extra)`` or
    ``None`` to skip a candidate. Returns ``(best_beta, best_candidate, extra, runtime)``.
    """
    _, val_df, _ = splits
    best = None
    total_runtime = 0.0
    for cand in candidates:
        t = time.time()
        result = fit_support_fn(cand)
        total_runtime += time.time() - t
        if result is None:
            continue
        beta_full, support_size, extra = result
        val_m = C.evaluate_predictions(val_df, spec, param_names, beta_full)
        score = val_m["log_likelihood"]
        if best is None or score > best["score"]:
            best = dict(score=score, beta=beta_full, cand=cand, extra=extra)
    if best is None:
        return None, None, None, total_runtime
    return best["beta"], best["cand"], best["extra"], total_runtime


def run_lasso(manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params,
              lambdas, gamma=0.0):
    train_df, _, _ = splits
    X_tr, Y_tr, _ = C.build_feature_tensor(train_df, spec)
    K = len(param_names)

    def fit(lmbda):
        beta_lasso = solve_mnl_lasso(X_tr, Y_tr, lmbda, np.zeros(K))
        active = get_active_indices(beta_lasso, threshold=1e-5)
        if len(active) == 0:
            return None
        beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, active, beta_lasso, K)
        return beta_full, len(active), lmbda

    beta_full, best_lambda, _, runtime = _tune_by_validation(lambdas, fit, splits, spec, param_names)
    if beta_full is None:
        return None
    row = base_row(manifest_row, splits, "L1-Lasso")
    row.update(score_support(beta_full, param_names, true_params, beta_true, true_active_idx))
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    row.update(penalty_lambda=best_lambda, target_support_size=row["selected_support_size"],
               runtime_sec=round(runtime, 4), status="ok")
    return C.make_result_row(**row)


def run_sparse_dcm(manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params,
                   candidates, gamma, max_iter, seed, config=None, label="Sparse-DCM"):
    train_df, _, _ = splits
    X_tr, Y_tr, _ = C.build_feature_tensor(train_df, spec)
    K = len(param_names)
    candidates = [m for m in candidates if m <= K]

    def fit(M):
        s_opt, _, _, names, solver_stats = sparse_dcm_solver(
            train_df, spec, M, greedy_start=False, rand_seed=seed + 1, gamma=gamma,
            max_iter=max_iter, config=config, return_stats=True,
        )
        support = np.where(np.array(s_opt) == 1)[0]
        beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, support, np.zeros(K), K)
        return beta_full, len(support), (M, solver_stats)

    beta_full, _, extra, runtime = _tune_by_validation(candidates, fit, splits, spec, param_names)
    if beta_full is None:
        return None
    best_M, stats = extra
    row = base_row(manifest_row, splits, label)
    row.update(score_support(beta_full, param_names, true_params, beta_true, true_active_idx))
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    # Computational metrics from the selected candidate's solve (RQ2/RQ3).
    row.update(
        target_support_size=best_M, gamma=gamma, runtime_sec=round(runtime, 4),
        n_master_solves=stats["n_master_solves"],
        n_root_master_solves=stats["n_root_master_solves"],
        n_perspective_root_solves=stats["n_perspective_root_solves"],
        n_root_rounding_solves=stats["n_root_rounding_solves"],
        n_primal_solves=stats["n_primal_solves"],
        n_fractional_primal_solves=stats["n_fractional_primal_solves"],
        n_oa_cuts=stats["n_oa_cuts"],
        n_fractional_cuts=stats["n_fractional_cuts"],
        n_bundle_certificates=stats["n_bundle_certificates"],
        n_screening_rounds=stats["n_screening_rounds"],
        n_screened_zero=stats["n_screened_zero"],
        n_screened_one=stats["n_screened_one"],
        n_screening_conflicts=stats["n_screening_conflicts"],
        screening_time_sec=stats["screening_time_sec"],
        n_bundle_screening_rounds=stats["n_bundle_screening_rounds"],
        n_bundle_screening_solves=stats["n_bundle_screening_solves"],
        bundle_screening_time_sec=stats["bundle_screening_time_sec"],
        perspective_root_time_sec=stats["perspective_root_time_sec"],
        perspective_root_primal=stats["perspective_root_primal"],
        perspective_root_gap=stats["perspective_root_gap"],
        perspective_root_fixed_s_gap=stats["perspective_root_fixed_s_gap"],
        remaining_binary_variables=stats["remaining_binary_variables"],
        root_lower_bound=stats["root_lower_bound"],
        optimality_gap=stats["optimality_gap"],
        global_lower_bound=stats["global_lower_bound"],
        n_global_master_checks=stats["n_global_master_checks"],
        max_inner_primal_dual_gap=stats["max_inner_primal_dual_gap"],
        n_inner_solver_warnings=stats["n_inner_solver_warnings"],
        status=stats["status"],
    )
    return C.make_result_row(**row), best_M


def run_big_m(manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params,
              target_m, gamma, time_budget):
    train_df, _, _ = splits
    K = len(param_names)
    t = time.time()
    s_opt, beta_values, z_est, runtime, names, status = solve_dcm_big_m(
        train_df, target_m, spec, gamma=gamma,
        coefficient_bound=None, time_budget_sec=time_budget
    )
    timeout = int(time.time() - t >= time_budget)
    # Refit unpenalised on the selected support for a fair comparison.
    support = np.where(np.array(s_opt) == 1)[0]
    X_tr, Y_tr, _ = C.build_feature_tensor(train_df, spec)
    if len(support) > 0:
        beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, support, np.zeros(K), K)
    else:
        beta_full = np.zeros(K)

    row = base_row(manifest_row, splits, "BigM-MINLP")
    row.update(score_support(beta_full, param_names, true_params, beta_true, true_active_idx))
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    row.update(target_support_size=target_m, gamma=gamma, time_limit_sec=time_budget,
               runtime_sec=round(runtime, 4), status=str(status), timeout=timeout)
    return C.make_result_row(**row)


# ============================================================
# Driver
# ============================================================
def already_done(out_path):
    if not os.path.exists(out_path):
        return set()
    df = pd.read_csv(out_path, usecols=["scenario_id", "method"])
    return set(zip(df["scenario_id"], df["method"]))


def run(args):
    manifest = pd.read_csv(args.manifest)
    if args.limit:
        manifest = manifest.head(args.limit)
    done = set() if args.overwrite else already_done(args.out)
    methods = set(args.methods)

    for i, manifest_row in manifest.iterrows():
        sid = manifest_row["scenario_id"]
        print(f"\n===== [{i + 1}/{len(manifest)}] {sid} =====")
        df, spec, param_names, beta_true, true_active_idx, true_params = load_scenario(manifest_row)
        splits = stratified_split(df, seed=2026 + int(manifest_row["seed"]))
        ctx = (manifest_row, splits, spec, param_names, beta_true, true_active_idx, true_params)
        rows = []

        if "Oracle" in methods and (sid, "Oracle") not in done:
            rows.append(run_oracle(*ctx))
        if "MNL" in methods and (sid, "MNL") not in done:
            r = run_full_mnl(*ctx, max_k=args.max_full_mnl_k)
            if r is not None:
                rows.append(r)
        if "L1-Lasso" in methods and (sid, "L1-Lasso") not in done:
            r = run_lasso(*ctx, lambdas=args.lasso_lambdas)
            if r is not None:
                rows.append(r)

        sparse_M = None
        if "Sparse-DCM" in methods and (sid, "Sparse-DCM") not in done:
            r = run_sparse_dcm(*ctx, candidates=args.support_candidates, gamma=args.gamma,
                               max_iter=args.max_iter, seed=int(manifest_row["seed"]))
            if r is not None:
                row, sparse_M = r
                rows.append(row)

        # RQ3 ablation: run each component variant as its own labelled method.
        if args.ablation:
            for label, config in ABLATION_VARIANTS:
                if (sid, label) in done:
                    continue
                r = run_sparse_dcm(*ctx, candidates=args.support_candidates, gamma=args.gamma,
                                   max_iter=args.max_iter, seed=int(manifest_row["seed"]),
                                   config=config, label=label)
                if r is not None:
                    rows.append(r[0])

        if "BigM-MINLP" in methods and (sid, "BigM-MINLP") not in done:
            K = len(param_names)
            if K <= args.big_m_max_k:
                target_m = sparse_M if sparse_M is not None else int(manifest_row["true_support_size"])
                rows.append(run_big_m(*ctx, target_m=target_m, gamma=args.gamma,
                                      time_budget=args.big_m_time_budget))
            else:
                print(f"  Skipping BigM-MINLP (K={K} > big_m_max_k={args.big_m_max_k}).")

        if rows:
            C.write_results(rows, args.out, append=True)
            print(f"  wrote {len(rows)} rows -> {args.out}")
            for r in rows:
                print(f"    {r['method']:<12} f1={r['support_f1']} exact={r['exact_recovery']} "
                      f"testLL={r['test_log_likelihood']:.1f} testAcc={r['test_accuracy']:.3f} "
                      f"t={r['runtime_sec']}s")


def parse_args():
    p = argparse.ArgumentParser(description="Run the synthetic DCM experiment grid.")
    p.add_argument("--manifest", default="synthetic_data/manifest.csv")
    p.add_argument("--out", default="../outputs/synthetic/synthetic_results.csv")
    p.add_argument("--methods", nargs="+",
                   default=["Oracle", "MNL", "L1-Lasso", "Sparse-DCM", "BigM-MINLP"])
    p.add_argument("--support-candidates", type=int, nargs="+", default=DEFAULT_SUPPORT_CANDIDATES)
    p.add_argument("--lasso-lambdas", type=float, nargs="+", default=DEFAULT_LASSO_LAMBDAS)
    p.add_argument("--gamma", type=float, default=1.0, help="Ridge weight for Sparse-DCM / big-M.")
    p.add_argument("--max-iter", type=int, default=50, help="Sparse-DCM outer iterations.")
    p.add_argument("--max-full-mnl-k", type=int, default=500, help="Skip full MNL above this K.")
    p.add_argument("--big-m-max-k", type=int, default=40, help="Skip big-M above this K.")
    p.add_argument("--big-m-time-budget", type=int, default=300, help="Big-M time budget (s).")
    p.add_argument("--limit", type=int, default=0, help="Only run the first N scenarios (0 = all).")
    p.add_argument("--ablation", action="store_true",
                   help="Also run the RQ3 Sparse-DCM component ablation variants.")
    p.add_argument("--overwrite", action="store_true", help="Ignore existing rows and recompute.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
