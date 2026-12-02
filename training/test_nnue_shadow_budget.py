# SPDX-License-Identifier: BSL-1.0
"""Exact-leaf control for the shadow estimator."""
import unittest

import numpy as np

try:
    from nnue_shadow_budget import Benchmark, evaluate, forward, seat_zero_estimate
except ModuleNotFoundError as e:
    if e.name != 'negamix_cpp':
        raise
    Benchmark = None


@unittest.skipIf(Benchmark is None, 'build native backend')
class ShadowBudgetTests(unittest.TestCase):
    def test_exact_conditional_values_reconstruct_counterfactual_q(self):
        for name in ('kuhn', 'kuhn13', 'leduc'):
            with self.subTest(game=name):
                game = Benchmark(name)
                counts = game.game.counts
                mask = np.arange(game.width)[None, :] < counts[:, None]
                rng = np.random.default_rng(108)
                p = (rng.random(mask.shape)+.1)*mask
                p /= p.sum(axis=1, keepdims=True)
                values = game.targets(p, game.inputs(p)).conditional[..., 0]
                reach = forward(p, game.tree)
                exact, _ = evaluate(p, reach, game.tree, 0)
                recovered = seat_zero_estimate(game.tree, game.histories, reach, values, game.scale)
                np.testing.assert_allclose(recovered, exact, atol=1e-14)


class BudgetErrorTests(unittest.TestCase):
    def test_weighted_error_account_attribution_and_decisions(self):
        from budget_error import BudgetErrors

        observer = BudgetErrors([7, 7, 8], [0, 1, 0], 0)
        old = np.array([[.5, .5], [.5, .5], [.5, .5]])
        candidate = np.array([[1., 0.], [1., 0.], [1., 0.]])
        observer.update(0., np.array([[1., 2., -3.], [4., 0., -3.]]), old, candidate, candidate,
                        np.array([.99, .001, 0.]), -.5, np.array([.25, -.25]))
        observer.update(.5, np.array([[0., 0., 1.], [1., 0., 0.]]), old, old, old,
                        np.array([.99, .001, 0.]), .5, np.array([.25, -.25]))
        report = observer.summary()
        np.testing.assert_allclose(report['weighted_signed_error'], [2/3, 1.])
        np.testing.assert_allclose(report['weighted_absolute_error'], [2/3, 1.])
        np.testing.assert_allclose(report['weighted_row_absolute_error'], [8/3, 3.])
        self.assertEqual(report['preferred_strict_flips'], [[1, 0], [0, 1]])
        self.assertEqual(report['movement_bin_counts'], [1, 0, 0, 1])
        np.testing.assert_allclose(report['rarity_weighted_errors'][0][1], [2/3, 0.])
        np.testing.assert_allclose(report['rarity_weighted_errors'][3][1], [5/3, 1.])
