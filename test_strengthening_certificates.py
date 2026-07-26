"""Correctness checks for perspective strengthening and residual certificates."""

from __future__ import annotations

import contextlib
import io
import itertools
import unittest

import numpy as np

from B02_sparse_DCM_outer_approximation import (
    _squared_k_support_penalty,
    _top_sum_excluding_each,
    aggregate_cut_certificate,
    apply_safe_screening,
    certificate_node_bound,
    make_residual_certificate,
    residual_screening_bounds,
    solve_opposite_assignment_bounds,
    solve_perspective_relaxation,
    solve_primal,
)


class StrengtheningCertificateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2027)
        n = 36
        cls.X = [
            rng.normal(size=(n, 2)),
            rng.normal(size=(n, 2)),
        ]
        beta = np.array([0.8, 0.0, -0.7, 0.0])
        utilities = np.column_stack([
            cls.X[0] @ beta[:2],
            cls.X[1] @ beta[2:],
        ])
        probabilities = np.exp(utilities - utilities.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        choices = np.array([rng.choice(2, p=row) for row in probabilities])
        cls.Y = np.eye(2)[choices]
        cls.gamma = 1.0
        cls.K = 4
        cls.M = 2

        cls.support_values = {}
        cls.support_outputs = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for size in range(cls.M + 1):
                for active in itertools.combinations(range(cls.K), size):
                    selection = np.zeros(cls.K)
                    selection[list(active)] = 1
                    output = solve_primal(
                        cls.X, cls.Y, selection, cls.gamma
                    )
                    cls.support_values[active] = output[1]
                    cls.support_outputs[active] = output

    def test_top_sum_excluding_each(self):
        values = np.array([5.0, 4.0, 2.0, 1.0])
        for count in range(5):
            actual = _top_sum_excluding_each(values, count)
            expected = []
            for k in range(len(values)):
                others = np.delete(values, k)
                take = min(count, len(others))
                expected.append(np.sort(others)[-take:].sum() if take else 0.0)
            np.testing.assert_allclose(actual, expected)

    def test_k_support_elimination_solves_weight_subproblem(self):
        beta = np.array([3.0, -2.0, 1.0, 0.5])
        value, gradient, selection = _squared_k_support_penalty(beta, 2)
        self.assertAlmostEqual(selection.sum(), 2.0)
        np.testing.assert_allclose(
            gradient,
            2 * beta / selection,
        )
        self.assertAlmostEqual(
            value,
            np.sum(beta ** 2 / selection),
        )
        rng = np.random.default_rng(18)
        for _ in range(100):
            candidate = rng.random(len(beta))
            candidate *= min(1.0, 2.0 / candidate.sum())
            candidate = np.maximum(candidate, 1e-8)
            self.assertLessEqual(
                value,
                np.sum(beta ** 2 / candidate) + 1e-8,
            )

    def test_certificate_forced_bounds_are_valid(self):
        certificates = []
        for active in [(0, 1), (2, 3)]:
            selection = np.zeros(self.K)
            selection[list(active)] = 1
            _, _, dual_value, gradient, _ = self.support_outputs[active]
            certificates.append(
                make_residual_certificate(selection, dual_value, gradient)
            )

        force_zero, force_one = residual_screening_bounds(
            certificates, self.K, self.M
        )
        for k in range(self.K):
            best_without = min(
                value for active, value in self.support_values.items()
                if k not in active
            )
            best_with = min(
                value for active, value in self.support_values.items()
                if k in active
            )
            self.assertLessEqual(force_zero[k], best_without + 1e-6)
            self.assertLessEqual(force_one[k], best_with + 1e-6)

    def test_safe_fixings_preserve_every_global_optimum(self):
        certificates = []
        for active, output in self.support_outputs.items():
            selection = np.zeros(self.K)
            selection[list(active)] = 1
            certificates.append(
                make_residual_certificate(selection, output[2], output[3])
            )

        optimum = min(self.support_values.values())
        optimal_supports = {
            active for active, value in self.support_values.items()
            if value <= optimum + 1e-7
        }
        incumbent_active = next(iter(optimal_supports))
        incumbent = np.zeros(self.K)
        incumbent[list(incumbent_active)] = 1
        fixed_zero, fixed_one, _, _, conflicts = apply_safe_screening(
            certificates,
            self.K,
            self.M,
            optimum,
            incumbent,
            set(),
            set(),
        )
        self.assertEqual(conflicts, 0)
        for active in optimal_supports:
            self.assertTrue(fixed_zero.isdisjoint(active))
            self.assertTrue(fixed_one.issubset(active))

    def test_restricted_bundle_bounds_are_valid(self):
        cuts = []
        for active in [(0, 1), (2, 3)]:
            selection = np.zeros(self.K)
            selection[list(active)] = 1
            _, _, dual_value, gradient, _ = self.support_outputs[active]
            cuts.append((selection, dual_value, gradient))

        incumbent = np.array([1.0, 1.0, 0.0, 0.0])
        stats = {"n_bundle_screening_solves": 0}
        bounds = solve_opposite_assignment_bounds(
            cuts,
            self.K,
            self.M,
            incumbent,
            set(),
            set(),
            stats,
        )
        self.assertEqual(stats["n_bundle_screening_solves"], self.K)
        for k in range(self.K):
            best_opposite = min(
                value for active, value in self.support_values.items()
                if (k in active) != (incumbent[k] > 0.5)
            )
            self.assertLessEqual(bounds[k], best_opposite + 1e-6)

    def test_fractional_residual_cut_is_valid_at_binary_supports(self):
        fractional_selection = np.array([0.7, 0.5, 0.4, 0.4])
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, dual_value, gradient, _ = solve_primal(
                self.X, self.Y, fractional_selection, self.gamma
            )
        for active, value in self.support_values.items():
            selection = np.zeros(self.K)
            selection[list(active)] = 1
            cut_value = dual_value + gradient @ (
                selection - fractional_selection
            )
            self.assertLessEqual(cut_value, value + 1e-6)

    def test_dual_weighted_bundle_certificate_is_valid(self):
        cuts = []
        for active in [(0, 1), (2, 3)]:
            selection = np.zeros(self.K)
            selection[list(active)] = 1
            _, _, dual_value, gradient, _ = self.support_outputs[active]
            cuts.append((selection, dual_value, gradient))

        certificate = aggregate_cut_certificate(cuts, [0.35, 0.65])
        for active, value in self.support_values.items():
            selection = np.zeros(self.K)
            selection[list(active)] = 1
            lower_bound = certificate[0] - certificate[1] @ selection
            self.assertLessEqual(lower_bound, value + 1e-6)

    def test_perspective_root_certificate_is_valid(self):
        stats = {
            "n_perspective_root_solves": 0,
            "perspective_root_time_sec": 0.0,
        }
        with contextlib.redirect_stdout(io.StringIO()):
            selection, primal, dual, gradient, diagnostics = (
                solve_perspective_relaxation(
                    self.X,
                    self.Y,
                    self.M,
                    self.gamma,
                    stats,
                )
            )
        self.assertTrue(diagnostics["solver_success"])
        certificate = make_residual_certificate(
            selection, dual, gradient
        )
        root_bound = certificate_node_bound(certificate, self.M)
        self.assertAlmostEqual(
            root_bound,
            diagnostics["certificate_lower_bound"],
            places=8,
        )
        self.assertAlmostEqual(
            primal - root_bound,
            diagnostics["primal_dual_gap"],
            places=8,
        )
        self.assertLessEqual(root_bound, min(self.support_values.values()) + 1e-6)
        for active, value in self.support_values.items():
            binary_selection = np.zeros(self.K)
            binary_selection[list(active)] = 1
            lower_bound = (
                certificate[0] - certificate[1] @ binary_selection
            )
            self.assertLessEqual(lower_bound, value + 1e-6)


if __name__ == "__main__":
    unittest.main()
