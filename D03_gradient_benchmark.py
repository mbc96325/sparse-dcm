"""Micro-benchmark: primal residual-based gradient vs dual-based gradient.

The paper claims the primal residual-based gradient computation is ~100x faster
than obtaining the same outer-approximation gradient from the dual problem
(whose number of variables |N|.|C| grows with the sample size). This script
substantiates that claim directly: for a range of sample sizes ``N`` it times a
single gradient evaluation both ways at a fixed support, verifies the two
gradients agree, and reports the speedup factor.

  * Primal: solve the (small) primal MNL and form the gradient from the choice
    residuals ``(P_{n,j} - y_{n,j})`` -- ``solve_primal`` in B02.
  * Dual:   solve the entropy-regularised dual (|N|.|J| variables) and form the
    gradient from the optimal dual solution -- ``solve_dual_dcm`` /
    ``compute_gradient`` in Z02.

Outputs:
  * ``outputs/tables/gradient_benchmark.csv`` -- per (K, rho, N, seed) timings + speedup.
  * ``outputs/figures/gradient_speedup_vs_N.(pdf|png)`` -- speedup vs N.

Usage
-----
    python D03_gradient_benchmark.py --sizes 500 1000 2000 5000 10000 --Ks 50 100 250 --rhos 0.0 0.3 0.6 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import D00_common as C
import D01_generate_pure_synthetic_dcm as D01
from B02_sparse_DCM_outer_approximation import solve_primal
import Z02_sparse_DCM as Z02


def make_instance(N, J, K, rho, seed):
    """Build an in-memory synthetic instance (no disk I/O) for timing."""
    rng = np.random.default_rng(D01.seed_for(N, J, K, 10, rho, "medium", seed))
    p_per_mode = D01.allocate_features(J, K - (J - 1))
    spec = D01.build_model_spec(J, p_per_mode)
    modes = D01.make_mode_names(J)

    columns = {}
    for j, mode in enumerate(modes):
        feats = D01.sample_correlated_features(rng, N, p_per_mode[j], rho)
        for k in range(p_per_mode[j]):
            columns[f"{mode}_v{k}"] = feats[:, k]
    df = pd.DataFrame(columns)
    param_names = D01.get_param_names(spec)
    beta, _ = D01.draw_true_beta(rng, param_names, s0=min(10, K), signal_scale="medium")
    df["CHOICE"] = 1
    X, _, _ = C.build_feature_tensor(df, spec)
    df["CHOICE"] = D01.simulate_choices(rng, X, beta)
    return df, spec, param_names


def fixed_support(K, M, seed):
    rng = np.random.default_rng(seed)
    s = np.zeros(K)
    s[rng.choice(K, size=min(M, K), replace=False)] = 1
    return s


def time_primal_gradient(X, Y, s, gamma):
    t = time.time()
    _, _, _, value_gradient, _ = solve_primal(X, Y, s, gamma)
    return time.time() - t, value_gradient


def time_dual_gradient(X, Y, s, gamma):
    # Suppress Z02's progress prints to keep benchmark output clean.
    with contextlib.redirect_stdout(io.StringIO()):
        t = time.time()
        _, alpha = Z02.solve_dual_dcm(X, Y, s, gamma)
        grad = Z02.compute_gradient(alpha, X, s, gamma)
        elapsed = time.time() - t
    return elapsed, grad


def run(args):
    rows = []
    Ks = args.Ks if args.Ks is not None else [args.K]
    rhos = args.rhos if args.rhos is not None else [args.rho]
    total = len(Ks) * len(rhos) * len(args.sizes) * len(args.seeds)
    run_id = 0
    for K in Ks:
        for rho in rhos:
            for N in args.sizes:
                for seed in args.seeds:
                    run_id += 1
                    df, spec, param_names = make_instance(N, args.J, K, rho, seed)
                    X, Y, _ = C.build_feature_tensor(df, spec)
                    s = fixed_support(len(param_names), args.support_size, seed)

                    t_primal, g_primal = time_primal_gradient(X, Y, s, args.gamma)
                    t_dual, g_dual = time_dual_gradient(X, Y, s, args.gamma)

                    # Agreement check: the two routes compute the same OA gradient.
                    denom = np.linalg.norm(g_primal) + 1e-12
                    rel_diff = float(np.linalg.norm(np.asarray(g_dual) - g_primal) / denom)

                    speedup = t_dual / t_primal if t_primal > 0 else float("nan")
                    rows.append({
                        "N": N, "J": args.J, "K": K, "rho": rho, "seed": seed,
                        "support_size": min(args.support_size, len(param_names)),
                        "t_primal_sec": t_primal, "t_dual_sec": t_dual,
                        "speedup": speedup, "grad_rel_diff": rel_diff,
                    })
                    print(f"[{run_id:>4}/{total}] K={K:>3} rho={rho:>3.1f} "
                          f"N={N:>6} seed={seed}: primal={t_primal*1e3:8.2f}ms  "
                          f"dual={t_dual*1e3:9.2f}ms  speedup={speedup:7.1f}x  "
                          f"grad_rel_diff={rel_diff:.2e}")

    df_res = pd.DataFrame(rows)
    os.makedirs(os.path.join(args.out_dir, "tables"), exist_ok=True)
    csv_path = os.path.join(args.out_dir, "tables", "gradient_benchmark.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved timings -> {csv_path}")

    max_diff = df_res["grad_rel_diff"].max()
    print(f"Max gradient relative difference across runs: {max_diff:.2e} "
          f"({'OK, gradients agree' if max_diff < 1e-3 else 'WARNING: gradients differ'})")

    # Figure: median speedup vs N (with min/max band), averaged by K/rho setting.
    agg = df_res.groupby(["K", "rho", "N"])["speedup"].agg(["median", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    first = agg[(agg["K"] == agg["K"].min()) & (agg["rho"] == agg["rho"].min())]
    ax.plot(first["N"], first["median"], marker="o", label="median speedup")
    ax.fill_between(first["N"], first["min"], first["max"], alpha=0.2, label="min-max range")
    ax.set_xlabel("Sample size $N$")
    ax.set_ylabel("Speedup (dual time / primal time)")
    ax.set_title("Primal residual-based gradient speedup vs. dual")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    os.makedirs(os.path.join(args.out_dir, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, "figures", f"gradient_speedup_vs_N.{ext}"),
                    bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {os.path.join(args.out_dir, 'figures', 'gradient_speedup_vs_N.(pdf|png)')}")


def parse_args():
    p = argparse.ArgumentParser(description="Primal vs dual gradient micro-benchmark.")
    p.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 5000, 10000])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--J", type=int, default=3, help="Number of alternatives.")
    p.add_argument("--K", type=int, default=50, help="Number of candidate coefficients.")
    p.add_argument("--rho", type=float, default=0.3, help="Feature correlation.")
    p.add_argument("--Ks", type=int, nargs="+", default=None, help="Grid of candidate-coefficient counts.")
    p.add_argument("--rhos", type=float, nargs="+", default=None, help="Grid of feature correlations.")
    p.add_argument("--support-size", type=int, default=10, help="Active support size for the test gradient.")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--out-dir", default="../outputs")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
