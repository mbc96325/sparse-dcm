"""Pure synthetic multinomial-logit (DCM) data generator.

This is the main computational testbed for the paper: it produces choice data
from a known sparse MNL so that support recovery, prediction and scalability can
be measured against ground truth for arbitrary numbers of alternatives,
candidate coefficients and true active coefficients.

Data-generating process
------------------------
For observation ``i`` and alternative ``j`` with alternative-specific attributes
``x_{ij}`` (length ``p_j``)::

    U_{ij} = ASC_j + x_{ij}' beta_j + eps_{ij},   eps ~ Gumbel(0, 1)
    P(y_i = j) = exp(V_{ij}) / sum_l exp(V_{il})

Only ``s0`` of the ``K = (J-1) ASCs + sum_j p_j`` candidate coefficients are
non-zero (the *true support*). Features within an alternative follow an
equicorrelation structure with correlation ``rho``. Signal strength scales the
magnitude of the active coefficients.

Outputs (per scenario, under ``--out-dir``)
-------------------------------------------
* ``<scenario_id>_data.csv``      -- one row per observation, a ``CHOICE`` column
  (values ``1..J``) and the alternative-specific feature columns.
* ``<scenario_id>_spec.pkl``      -- the model specification dict consumed by
  :func:`D00_common.build_feature_tensor`.
* ``<scenario_id>_beta_true.csv`` -- ground-truth coefficients (``beta_names``,
  ``beta_values``) in the canonical parameter order.
* ``manifest.csv``                -- one row per scenario with every grid factor
  and the file paths, so the runner can iterate without re-deriving settings.

The feature columns are named ``<mode>_v<k>`` and the modes ``ALT1..ALTJ`` with
``ALT1`` the reference alternative, so the resulting parameter names follow the
same ``ASC_<mode>`` / ``B_<feature>_<mode>`` convention as every other dataset.
"""

from __future__ import annotations

import argparse
import os
import pickle as pkl
from collections import OrderedDict
from itertools import product

import numpy as np
import pandas as pd

from D00_common import (
    SOCIAL_DEMO_KEY,
    build_feature_tensor,
    get_param_names,
    mnl_probabilities,
)


# Magnitude of the active coefficients for each signal level. Active values are
# drawn uniformly from +/- [low, high] so signs are mixed.
SIGNAL_SCALES = {
    "weak": (0.10, 0.30),
    "medium": (0.40, 0.80),
    "strong": (1.00, 2.00),
}


def make_mode_names(J):
    return [f"ALT{j + 1}" for j in range(J)]


def allocate_features(J, num_feature_slots):
    """Split ``num_feature_slots`` feature columns as evenly as possible over J modes."""
    base = num_feature_slots // J
    remainder = num_feature_slots % J
    return [base + (1 if j < remainder else 0) for j in range(J)]


def build_model_spec(J, p_per_mode):
    """Return a model-spec dict for ``J`` modes with ``p_per_mode[j]`` features each.

    Pure synthetic data has no shared socio-demographics, so ``SocialDemo`` is
    empty and every feature is alternative-specific.
    """
    modes = make_mode_names(J)
    spec = OrderedDict()
    spec[SOCIAL_DEMO_KEY] = []
    for j, mode in enumerate(modes):
        spec[mode] = [f"{mode}_v{k}" for k in range(p_per_mode[j])]
    return spec


def sample_correlated_features(rng, n_rows, n_cols, rho):
    """Draw ``(n_rows, n_cols)`` standard-normal features with equicorrelation ``rho``.

    Uses the one-factor decomposition ``x = sqrt(rho) * g_common + sqrt(1-rho) * g_idiosyncratic``,
    which yields ``corr(x_a, x_b) = rho`` for ``a != b`` and unit variance.
    """
    if n_cols == 0:
        return np.zeros((n_rows, 0))
    rho = float(np.clip(rho, 0.0, 0.999))
    common = rng.standard_normal((n_rows, 1))
    idiosyncratic = rng.standard_normal((n_rows, n_cols))
    return np.sqrt(rho) * common + np.sqrt(1.0 - rho) * idiosyncratic


def draw_true_beta(rng, param_names, s0, signal_scale):
    """Pick ``s0`` active parameters and assign signed magnitudes for the signal level.

    Returns a full-length coefficient vector and the list of active parameter names.
    """
    K = len(param_names)
    s0 = min(s0, K)
    low, high = SIGNAL_SCALES[signal_scale]
    active_idx = rng.choice(K, size=s0, replace=False)

    beta = np.zeros(K)
    magnitudes = rng.uniform(low, high, size=s0)
    signs = rng.choice([-1.0, 1.0], size=s0)
    beta[active_idx] = magnitudes * signs
    active_params = [param_names[i] for i in sorted(active_idx)]
    return beta, active_params


def simulate_choices(rng, X, beta):
    """Draw choices from the MNL implied by ``beta`` using Gumbel-noise utilities."""
    P, V, _ = mnl_probabilities(beta, X)
    N, J = V.shape
    # Gumbel-max draw is equivalent to sampling from the softmax probabilities;
    # sample directly from P for numerical stability.
    cumulative = np.cumsum(P, axis=1)
    draws = rng.random((N, 1))
    choices = (draws < cumulative).argmax(axis=1) + 1
    return choices.astype(int)


def scenario_id(N, J, K, s0, rho, signal, seed):
    rho_tag = f"{int(round(rho * 100)):03d}"
    return f"N{N}_J{J}_K{K}_s{s0}_rho{rho_tag}_{signal}_seed{seed}"


def generate_scenario(N, J, K, s0, rho, signal, seed, out_dir, save=True):
    """Generate one synthetic scenario; return its manifest row (a dict).

    ``K`` is the total candidate-coefficient count, inclusive of the ``J-1``
    alternative-specific constants.
    """
    if signal not in SIGNAL_SCALES:
        raise ValueError(f"signal must be one of {list(SIGNAL_SCALES)}; got {signal!r}.")
    num_ascs = J - 1
    num_feature_slots = K - num_ascs
    if num_feature_slots < J:
        raise ValueError(
            f"K={K} too small for J={J}: need at least {num_ascs + J} "
            f"(one ASC per non-reference mode plus one feature per mode)."
        )

    rng = np.random.default_rng(seed_for(N, J, K, s0, rho, signal, seed))
    p_per_mode = allocate_features(J, num_feature_slots)
    model_spec = build_model_spec(J, p_per_mode)
    modes = make_mode_names(J)
    param_names = get_param_names(model_spec)
    assert len(param_names) == K, (len(param_names), K)

    # Build the raw feature dataframe (one block of columns per alternative).
    columns = {}
    for j, mode in enumerate(modes):
        feats = sample_correlated_features(rng, N, p_per_mode[j], rho)
        for k in range(p_per_mode[j]):
            columns[f"{mode}_v{k}"] = feats[:, k]
    df = pd.DataFrame(columns)

    beta_true, active_params = draw_true_beta(rng, param_names, s0, signal)

    # Use a temporary CHOICE column so the tensor builder accepts the frame, then
    # overwrite with the simulated choices.
    df["CHOICE"] = 1
    X, _, param_names_check = build_feature_tensor(df, model_spec)
    assert list(param_names_check) == list(param_names)
    df["CHOICE"] = simulate_choices(rng, X, beta_true)

    sid = scenario_id(N, J, K, s0, rho, signal, seed)
    paths = {
        "data_path": os.path.join(out_dir, f"{sid}_data.csv"),
        "spec_path": os.path.join(out_dir, f"{sid}_spec.pkl"),
        "beta_path": os.path.join(out_dir, f"{sid}_beta_true.csv"),
    }
    if save:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(paths["data_path"], index=False)
        with open(paths["spec_path"], "wb") as fh:
            pkl.dump(dict(model_spec), fh)
        pd.DataFrame({"beta_names": param_names, "beta_values": beta_true}).to_csv(
            paths["beta_path"], index=False
        )

    choice_counts = np.bincount(df["CHOICE"].to_numpy(), minlength=J + 1)[1:]
    return {
        "scenario_id": sid,
        "dataset": "synthetic",
        "N": N,
        "num_alternatives": J,
        "num_candidates": K,
        "true_support_size": min(s0, K),
        "feature_correlation": rho,
        "signal_scale": signal,
        "seed": seed,
        "active_params": ";".join(active_params),
        "min_choice_share": float(choice_counts.min() / N),
        **paths,
    }


def seed_for(N, J, K, s0, rho, signal, seed):
    """Deterministic per-scenario RNG seed that varies with every grid factor."""
    signal_code = list(SIGNAL_SCALES).index(signal)
    key = (
        (seed + 1) * 1_000_003
        + N * 131
        + J * 17
        + K * 7
        + s0 * 101
        + int(round(rho * 100)) * 13
        + signal_code * 3
    )
    return key % (2 ** 32)


# ============================================================
# Predefined staged grids (see EXPERIMENT_PLAN.md)
# ============================================================
def pilot_grid():
    grid = []
    for N, J, K, s0, rho, signal, seed in product(
        [1000, 5000], [3], [50, 100], [5, 10], [0.0, 0.6], ["medium"], [0, 1, 2]
    ):
        grid.append(dict(N=N, J=J, K=K, s0=s0, rho=rho, signal=signal, seed=seed))
    return grid


def main_grid():
    grid = []
    for N, J, K, s0, rho, signal, seed in product(
        [500, 1000, 5000, 10000], [3], [25, 50, 100, 250, 500], [5, 10, 20],
        [0.0, 0.3, 0.6, 0.8], ["medium"], [0, 1, 2, 3, 4]
    ):
        grid.append(dict(N=N, J=J, K=K, s0=s0, rho=rho, signal=signal, seed=seed))
    return grid


def scaling_grid():
    grid = []
    for J, K, seed in product([3, 5, 10], [25, 50, 100, 250, 500, 1000], [0, 1, 2]):
        grid.append(dict(N=5000, J=J, K=K, s0=10, rho=0.3, signal="medium", seed=seed))
    return grid


def stress_grid():
    grid = []
    for N, K, s0, seed in product([5000], [250, 500, 1000], [20, 50], [0, 1, 2]):
        grid.append(dict(N=N, J=3, K=K, s0=s0, rho=0.8, signal="weak", seed=seed))
    return grid


GRIDS = {
    "pilot": pilot_grid,
    "main": main_grid,
    "scaling": scaling_grid,
    "stress": stress_grid,
}


def run_grid(grid_name, out_dir):
    grid = GRIDS[grid_name]()
    print(f"Generating '{grid_name}' grid: {len(grid)} scenarios -> {out_dir}")
    manifest_rows = []
    for i, cfg in enumerate(grid):
        row = generate_scenario(out_dir=out_dir, **cfg)
        manifest_rows.append(row)
        print(f"  [{i + 1}/{len(grid)}] {row['scenario_id']} "
              f"(min choice share {row['min_choice_share']:.3f})")

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(out_dir, "manifest.csv")
    if os.path.exists(manifest_path):
        prior = pd.read_csv(manifest_path)
        manifest = (
            pd.concat([prior, manifest], ignore_index=True)
            .drop_duplicates(subset="scenario_id", keep="last")
        )
    os.makedirs(out_dir, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    print(f"Wrote manifest with {len(manifest)} scenarios to {manifest_path}")
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Generate pure synthetic DCM datasets.")
    parser.add_argument("--grid", choices=list(GRIDS), default="pilot",
                        help="Which predefined staged grid to generate (default: pilot).")
    parser.add_argument("--out-dir", default="synthetic_data",
                        help="Directory for generated datasets and the manifest.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_grid(args.grid, args.out_dir)
