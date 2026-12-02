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
