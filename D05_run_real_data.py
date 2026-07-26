"""Run Sparse-DCM, full MNL, and L1-Lasso on real choice datasets.

Real datasets do not have a known true support, so this runner reports
predictive performance, selected support size, runtime, and solver diagnostics.
The output uses the shared ``D00_common.RESULT_SCHEMA_FIELDS`` schema so it can
be summarized alongside the synthetic experiments.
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
from D02_run_synthetic_grid import stratified_split


DEFAULT_SUPPORT_CANDIDATES = [3, 5, 8, 10, 12, 16, 20, 30]
DEFAULT_LASSO_LAMBDAS = [0, 0.5, 1, 2, 5, 10, 20, 50, 100]


def swissmetro_spec():
    with open("swiss_data/Model_specification.pkl", "rb") as fh:
        return pkl.load(fh)


def london_lpmc_spec():
    """Model specification for the processed four-alternative LPMC table."""
    return {
        "SocialDemo": [
            "female",
            "driving_license",
            "car_ownership",
            "purpose_HBW",
            "purpose_HBE",
            "purpose_HBO",
            "purpose_EB",
            "purpose_NHBO",
            "travel_Mon",
            "travel_Tue2Thu",
            "travel_Fri",
            "travel_Sat",
            "travel_Sun",
        ],
        "WALK": ["dur_walking"],
        "CYCLE": ["dur_cycling"],
        "PT": [
            "dur_pt_access",
            "dur_pt_rail",
            "dur_pt_bus",
            "dur_pt_int",
            "pt_interchanges",
            "cost_transit",
        ],
        "DRIVE": [
            "dur_driving",
            "cost_driving_fuel",
            "cost_driving_ccharge",
            "driving_traffic_percent",
        ],
    }


def nhts_trip_purpose_spec():
    """Model specification for the raw 50k NHTS trip-purpose extract."""
    return {
        "SocialDemo": [],
        "SHOPPING": ["TRAVDAY_SUN", "TRAVDAY_SAT", "FLEXTIME_NEW"],
        "SOCIAL": ["TRAVDAY_SUN", "TRAVDAY_SAT", "MODE_1"],
        "WORKING": [
            "WKFTPT_FULL",
            "OCCAT_SERVICE",
            "OCCAT_MANU",
            "STRTTIME_MORNING_PEAK",
            "FLEXTIME_NEW",
        ],
        "OTHERS": [
            "ADULT_NO_CHI",
            "ADULT_CHI_15",
            "PRMACT_HOMEMAKER",
            "PRMACT_RETIRED",
            "PRMACT_SCHOOL",
            "STRTTIME_NOON",
        ],
    }


def catsup_spec():
    return {
        "SocialDemo": [],
        "HEINZ41": ["price_heinz41", "disp_heinz41", "feat_heinz41"],
        "HEINZ32": ["price_heinz32", "disp_heinz32", "feat_heinz32"],
        "HEINZ28": ["price_heinz28", "disp_heinz28", "feat_heinz28"],
        "HUNTS32": ["price_hunts32", "disp_hunts32", "feat_hunts32"],
    }


def cracker_spec():
    return {
        "SocialDemo": [],
        "SUNSHINE": ["price_sunshine", "disp_sunshine", "feat_sunshine"],
        "KLEEBLER": ["price_kleebler", "disp_kleebler", "feat_kleebler"],
        "NABISCO": ["price_nabisco", "disp_nabisco", "feat_nabisco"],
        "PRIVATE": ["price_private", "disp_private", "feat_private"],
    }


def electricity_spec():
    return {
        "SocialDemo": [],
        "ALT1": ["pf1", "cl1", "loc1", "wk1", "tod1", "seas1"],
        "ALT2": ["pf2", "cl2", "loc2", "wk2", "tod2", "seas2"],
        "ALT3": ["pf3", "cl3", "loc3", "wk3", "tod3", "seas3"],
        "ALT4": ["pf4", "cl4", "loc4", "wk4", "tod4", "seas4"],
    }


def margarine_spec():
    return {
        "SocialDemo": ["Income", "Fs3_4", "Fs5_", "Fam_Size", "college", "whtcollar", "retired"],
        "PPK_STK": ["price_PPk_Stk"],
        "PBB_STK": ["price_PBB_Stk"],
        "PFL_STK": ["price_PFl_Stk"],
        "PHSE_STK": ["price_PHse_Stk"],
        "PGEN_STK": ["price_PGen_Stk"],
        "PIMP_STK": ["price_PImp_Stk"],
        "PSS_TUB": ["price_PSS_Tub"],
        "PPK_TUB": ["price_PPk_Tub"],
        "PFL_TUB": ["price_PFl_Tub"],
        "PHSE_TUB": ["price_PHse_Tub"],
    }


def heating_spec():
    return {
        "SocialDemo": ["income", "agehed", "rooms", "region_mountn", "region_ncostl", "region_scostl"],
        "GC": ["ic_gc", "oc_gc", "pb_gc"],
        "GR": ["ic_gr", "oc_gr", "pb_gr"],
        "EC": ["ic_ec", "oc_ec", "pb_ec"],
        "ER": ["ic_er", "oc_er", "pb_er"],
        "HP": ["ic_hp", "oc_hp", "pb_hp"],
    }


def fishing_spec():
    return {
        "SocialDemo": ["income"],
        "BEACH": ["price_beach", "catch_beach"],
        "PIER": ["price_pier", "catch_pier"],
        "BOAT": ["price_boat", "catch_boat"],
        "CHARTER": ["price_charter", "catch_charter"],
    }


def hc_spec():
    return {
        "SocialDemo": ["income"],
        "GCC": ["ich_gcc", "och_gcc"],
        "ECC": ["ich_ecc", "och_ecc"],
        "ERC": ["ich_erc", "och_erc"],
        "HPC": ["ich_hpc", "och_hpc"],
        "GC": ["ich_gc", "och_gc"],
        "EC": ["ich_ec", "och_ec"],
        "ER": ["ich_er", "och_er"],
    }


def japanese_fdi_country_spec():
    attrs = [
        "wage", "unemp", "elig", "area", "scrate", "ctaxrate",
        "gdp", "harris", "krugman", "domind", "japind", "network",
    ]
    return {
        "SocialDemo": [],
        **{country: [f"{attr}_{country}" for attr in attrs]
           for country in ["BE", "DE", "ES", "FR", "IE", "IT", "NL", "PT", "UK"]},
    }


def camera_spec():
    attrs = ["canon", "sony", "nikon", "panasonic", "pixels", "zoom", "video", "swivel", "wifi", "price"]
    return {
        "SocialDemo": [],
        **{f"CAM{alt}": [f"{attr}_alt{alt}" for attr in attrs] for alt in range(1, 6)},
    }


def bank_spec():
    return {
        "SocialDemo": ["age", "income", "gender"],
        "NO": ["zero_no"],
        "YES": [
            "Med_FInt", "Low_FInt", "Med_VInt", "Rewrd_2", "Rewrd_3", "Rewrd_4",
            "Med_Fee", "Low_Fee", "Bank_B", "Out_State", "Med_Rebate",
            "High_Rebate", "High_CredLine", "Long_Grace",
        ],
    }


def orange_juice_spec():
    attrs = ["price", "deal", "feat", "profit"]
    return {
        "SocialDemo": [],
        **{f"BRAND{brand}": [f"{attr}_b{brand}" for attr in attrs] for brand in range(1, 12)},
    }


def tuna_spec():
    attrs = ["NSALE", "LPRICE", "LWHPRIC"]
    return {
        "SocialDemo": ["FULLCUST"],
        **{f"BRAND{brand}": [f"{attr}{brand}" for attr in attrs] for brand in range(1, 8)},
    }


DATASET_CONFIGS = {
    "swissmetro": {
        "path": "swiss_data/swissmetro_all_samples.csv",
        "choice_col": "CHOICE",
        "spec_fn": swissmetro_spec,
        "note": "Swissmetro stated-preference mode choice",
    },
    "london_lpmc": {
        "path": "real_data/london_lpmc/data_London.csv",
        "choice_col": "travel_mode",
        "spec_fn": london_lpmc_spec,
        "note": "London Passenger Mode Choice full processed table",
    },
    "nhts_trip_purpose": {
        "path": "real_data/nhts_trip_purpose/data_trip_purpose_50k.csv",
        "choice_col": "TRIPPURP",
        "spec_fn": nhts_trip_purpose_spec,
        "note": "NHTS 50k trip-purpose extract",
    },
    "catsup": {
        "path": "real_data/external_choice/prepared/catsup.csv",
        "choice_col": "CHOICE",
        "spec_fn": catsup_spec,
        "note": "CRAN mlogit Catsup brand-choice dataset",
    },
    "cracker": {
        "path": "real_data/external_choice/prepared/cracker.csv",
        "choice_col": "CHOICE",
        "spec_fn": cracker_spec,
        "note": "CRAN mlogit Cracker brand-choice dataset",
    },
    "electricity": {
        "path": "real_data/external_choice/prepared/electricity.csv",
        "choice_col": "CHOICE",
        "spec_fn": electricity_spec,
        "note": "CRAN mlogit Electricity supplier-choice dataset",
    },
    "margarine": {
        "path": "real_data/external_choice/prepared/margarine.csv",
        "choice_col": "CHOICE",
        "spec_fn": margarine_spec,
        "note": "CRAN bayesm Margarine household purchase dataset",
    },
    "heating": {
        "path": "real_data/external_choice/prepared/heating.csv",
        "choice_col": "CHOICE",
        "spec_fn": heating_spec,
        "note": "CRAN mlogit Heating system-choice dataset",
    },
    "fishing": {
        "path": "real_data/external_choice/prepared/fishing.csv",
        "choice_col": "CHOICE",
        "spec_fn": fishing_spec,
        "note": "CRAN mlogit Fishing recreation-mode dataset",
    },
    "hc": {
        "path": "real_data/external_choice/prepared/hc.csv",
        "choice_col": "CHOICE",
        "spec_fn": hc_spec,
        "note": "CRAN mlogit HC heating/cooling system-choice dataset",
    },
    "japanese_fdi_country": {
        "path": "real_data/external_choice/prepared/japanese_fdi_country.csv",
        "choice_col": "CHOICE",
        "spec_fn": japanese_fdi_country_spec,
        "note": "CRAN mlogit JapaneseFDI country-level aggregation",
    },
    "camera": {
        "path": "real_data/external_choice/prepared/camera.csv",
        "choice_col": "CHOICE",
        "spec_fn": camera_spec,
        "note": "CRAN bayesm camera conjoint choice dataset",
    },
    "bank": {
        "path": "real_data/external_choice/prepared/bank.csv",
        "choice_col": "CHOICE",
        "spec_fn": bank_spec,
        "note": "CRAN bayesm bank binary choice dataset",
    },
    "orange_juice": {
        "path": "real_data/external_choice/prepared/orange_juice.csv",
        "choice_col": "CHOICE",
        "spec_fn": orange_juice_spec,
        "note": "CRAN bayesm orangeJuice store-week brand-choice proxy",
    },
    "tuna": {
        "path": "real_data/external_choice/prepared/tuna.csv",
        "choice_col": "CHOICE",
        "spec_fn": tuna_spec,
        "note": "CRAN bayesm tuna weekly brand-choice proxy",
    },
}


def normalize_choice_column(df, choice_col):
    out = df.copy()
    if choice_col != "CHOICE":
        out["CHOICE"] = out[choice_col].astype(int)
    else:
        out["CHOICE"] = out["CHOICE"].astype(int)
    return out


def check_spec_columns(df, spec, dataset):
    missing = []
    for cols in spec.values():
        for col in cols:
            if col not in df.columns:
                missing.append(col)
    if missing:
        raise KeyError(f"{dataset}: model specification columns missing from data: {sorted(set(missing))}")


def standardize_features(train_df, val_df, test_df, spec):
    """Z-score referenced features using training-set moments."""
    frames = [train_df.copy(), val_df.copy(), test_df.copy()]
    feature_cols = []
    for cols in spec.values():
        feature_cols.extend(cols)
    feature_cols = sorted(set(feature_cols))
    for col in feature_cols:
        mean = frames[0][col].astype(float).mean()
        std = frames[0][col].astype(float).std(ddof=0)
        if not np.isfinite(std) or std < 1e-12:
            std = 1.0
        for frame in frames:
            frame[col] = (frame[col].astype(float) - mean) / std
    return tuple(frames)


def load_real_splits(dataset, seed, standardize=True):
    cfg = DATASET_CONFIGS[dataset]
    df = pd.read_csv(cfg["path"])
    df = normalize_choice_column(df, cfg["choice_col"])
    spec = cfg["spec_fn"]()
    check_spec_columns(df, spec, dataset)

    train_df, val_df, test_df = stratified_split(df, seed=seed, frac_train=0.5, frac_val=0.2)
    if standardize:
        train_df, val_df, test_df = standardize_features(train_df, val_df, test_df, spec)
    param_names = C.get_param_names(spec)
    return cfg, spec, param_names, (train_df, val_df, test_df)


def base_row(dataset, scenario_id, seed, splits, spec, param_names, method, notes):
    train_df, val_df, test_df = splits
    return dict(
        dataset=dataset,
        scenario_id=scenario_id,
        method=method,
        seed=seed,
        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),
        num_alternatives=len(C.get_modes(spec)),
        num_candidates=len(param_names),
        true_support_size=None,
        feature_correlation=None,
        signal_scale=None,
        notes=notes,
    )


def add_prediction_metrics(row, splits, spec, param_names, beta_full):
    for tag, frame in (("train", splits[0]), ("val", splits[1]), ("test", splits[2])):
        metrics = C.evaluate_predictions(frame, spec, param_names, beta_full)
        row[f"{tag}_log_likelihood"] = metrics["log_likelihood"]
        row[f"{tag}_accuracy"] = metrics["accuracy"]
    return row


def selected_params_from_beta(beta_full, param_names, threshold=1e-6):
    active = get_active_indices(beta_full, threshold=threshold)
    return active, [param_names[i] for i in active]


def finish_real_row(row, beta_full, param_names):
    active, selected_params = selected_params_from_beta(beta_full, param_names)
    row.update(
        selected_support_size=len(active),
        selected_params=selected_params,
        support_precision=None,
        support_recall=None,
        support_f1=None,
        exact_recovery=None,
        coef_rmse=None,
        z_est=None,
        z_true=None,
    )
    return row


def tune_by_validation(candidates, fit_fn, splits, spec, param_names):
    best = None
    total_runtime = 0.0
    for candidate in candidates:
        start = time.time()
        result = fit_fn(candidate)
        total_runtime += time.time() - start
        if result is None:
            continue
        beta_full, extra = result
        val_metrics = C.evaluate_predictions(splits[1], spec, param_names, beta_full)
        score = val_metrics["log_likelihood"]
        if best is None or score > best["score"]:
            best = {"score": score, "candidate": candidate, "beta": beta_full, "extra": extra}
    if best is None:
        return None, None, None, total_runtime
    return best["beta"], best["candidate"], best["extra"], total_runtime


def run_full_mnl(dataset, scenario_id, seed, splits, spec, param_names, notes):
    X_tr, Y_tr, _ = C.build_feature_tensor(splits[0], spec)
    K = len(param_names)
    start = time.time()
    beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, np.arange(K), np.zeros(K), K)
    runtime = time.time() - start
    row = base_row(dataset, scenario_id, seed, splits, spec, param_names, "MNL", notes)
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    finish_real_row(row, beta_full, param_names)
    row.update(target_support_size=K, runtime_sec=round(runtime, 4), status="ok")
    return C.make_result_row(**row)


def run_lasso(dataset, scenario_id, seed, splits, spec, param_names, lambdas, notes):
    X_tr, Y_tr, _ = C.build_feature_tensor(splits[0], spec)
    K = len(param_names)

    def fit(lmbda):
        beta_lasso = solve_mnl_lasso(X_tr, Y_tr, lmbda, np.zeros(K))
        active = get_active_indices(beta_lasso, threshold=1e-5)
        if len(active) == 0:
            return None
        beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, active, beta_lasso, K)
        return beta_full, {"lambda": lmbda}

    beta_full, best_lambda, _, runtime = tune_by_validation(lambdas, fit, splits, spec, param_names)
    if beta_full is None:
        return None
    row = base_row(dataset, scenario_id, seed, splits, spec, param_names, "L1-Lasso", notes)
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    finish_real_row(row, beta_full, param_names)
    row.update(
        penalty_lambda=best_lambda,
        target_support_size=row["selected_support_size"],
        runtime_sec=round(runtime, 4),
        status="ok",
    )
    return C.make_result_row(**row)


def run_sparse_dcm(dataset, scenario_id, seed, splits, spec, param_names,
                   support_candidates, gamma, max_iter, notes):
    X_tr, Y_tr, _ = C.build_feature_tensor(splits[0], spec)
    K = len(param_names)
    candidates = [m for m in support_candidates if m <= K]

    def fit(M):
        s_opt, _, _, _, stats = sparse_dcm_solver(
            splits[0],
            spec,
            M,
            greedy_start=False,
            rand_seed=seed + 1,
            gamma=gamma,
            max_iter=max_iter,
            return_stats=True,
        )
        support = np.where(np.asarray(s_opt) == 1)[0]
        beta_full, _ = refit_mnl_on_support(X_tr, Y_tr, support, np.zeros(K), K)
        return beta_full, {"M": M, "stats": stats}

    beta_full, best_M, extra, runtime = tune_by_validation(candidates, fit, splits, spec, param_names)
    if beta_full is None:
        return None
    stats = extra["stats"]
    row = base_row(dataset, scenario_id, seed, splits, spec, param_names, "Sparse-DCM", notes)
    add_prediction_metrics(row, splits, spec, param_names, beta_full)
    finish_real_row(row, beta_full, param_names)
    row.update(
        target_support_size=best_M,
        gamma=gamma,
        runtime_sec=round(runtime, 4),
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
    return C.make_result_row(**row)


def already_done(out_path):
    if not os.path.exists(out_path):
        return set()
    df = pd.read_csv(out_path, usecols=["scenario_id", "method"])
    return set(zip(df["scenario_id"], df["method"]))


def run(args):
    done = set() if args.overwrite else already_done(args.out)
    methods = set(args.methods)
    rows_written = 0
    for dataset in args.datasets:
        for seed in args.seeds:
            scenario_id = f"{dataset}_seed{seed}"
            print(f"\n===== {scenario_id} =====")
            cfg, spec, param_names, splits = load_real_splits(
                dataset, seed=2026 + seed, standardize=not args.no_standardize
            )
            notes = cfg["note"]
            rows = []
            if "MNL" in methods and (scenario_id, "MNL") not in done:
                rows.append(run_full_mnl(dataset, scenario_id, seed, splits, spec, param_names, notes))
            if "L1-Lasso" in methods and (scenario_id, "L1-Lasso") not in done:
                row = run_lasso(
                    dataset, scenario_id, seed, splits, spec, param_names,
                    lambdas=args.lasso_lambdas, notes=notes,
                )
                if row is not None:
                    rows.append(row)
            if "Sparse-DCM" in methods and (scenario_id, "Sparse-DCM") not in done:
                row = run_sparse_dcm(
                    dataset, scenario_id, seed, splits, spec, param_names,
                    support_candidates=args.support_candidates, gamma=args.gamma,
                    max_iter=args.max_iter, notes=notes,
                )
                if row is not None:
                    rows.append(row)
            if rows:
                C.write_results(rows, args.out, append=True)
                rows_written += len(rows)
                print(f"  wrote {len(rows)} rows -> {args.out}")
                for row in rows:
                    test_ll_per_obs = row["test_log_likelihood"] / row["n_test"]
                    print(
                        f"    {row['method']:<10} testLL/obs={test_ll_per_obs:.4f} "
                        f"acc={row['test_accuracy']:.3f} size={row['selected_support_size']} "
                        f"status={row['status']} t={row['runtime_sec']}s"
                    )
    print(f"\nDone. Wrote {rows_written} new rows.")


def parse_args():
    parser = argparse.ArgumentParser(description="Run real-data Sparse-DCM experiments.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", default=["MNL", "L1-Lasso", "Sparse-DCM"])
    parser.add_argument("--support-candidates", type=int, nargs="+", default=DEFAULT_SUPPORT_CANDIDATES)
    parser.add_argument("--lasso-lambdas", type=float, nargs="+", default=DEFAULT_LASSO_LAMBDAS)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--out", default="../outputs/real/real_results.csv")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-standardize", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
