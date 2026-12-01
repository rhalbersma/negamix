"""Numerical controls for revisiting NNUE convergence. SPDX-License-Identifier: BSL-1.0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import load
from generic_neural_tree import evaluate, forward, policy, realization
from nnue_recovery_factor import train
from nnue_recovery_hybrids import averaging_rate, belief_cfv, run
from nnue_recovery_reference import initial_regret


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_posterior_counterfactual(self):
        for name in ('kuhn', 'leduc'):
            game = Benchmark(name)
            counts = game.game.counts
            for profile in (initial_regret(game, 42), game.exact_policy()):
                p = policy(profile, counts)
                reach = game.inputs(p)
                posterior, _ = game.posterior(reach)
                tree_reach = forward(p, game.tree)
                for seat in (0, 1):
                    q, _ = evaluate(p, tree_reach, game.tree, seat)
                    actual, _ = belief_cfv(game, p, reach, posterior, q, seat)
                    np.testing.assert_allclose(q, actual, rtol=0., atol=3e-15)

    def test_realization_average_and_zero_reach(self):
        game = Benchmark('kuhn')
        counts = game.game.counts
        rng = np.random.default_rng(42)
        samples = []
        for t in range(1, 8):
            p = policy((rng.uniform(size=(len(counts), game.width)) > .5).astype(float), counts)
            samples.append(realization(p, forward(p, game.tree), game.tree))
        for power in (1, 2):
            acc = np.zeros_like(samples[0])
            for t, component in enumerate(samples, 1):
                rate = averaging_rate(t, power)
                acc = (1. - rate) * acc + rate * component
            weight = np.arange(1., len(samples) + 1.) ** power
            np.testing.assert_allclose(acc, np.average(samples, weights=weight, axis=0), atol=1e-15)
        uniform = policy(np.zeros_like(samples[0]), counts)
        for i, count in enumerate(counts):
            np.testing.assert_array_equal(uniform[i, :count], np.full(count, 1. / count))

    def test_average_substitution_leaves_current_identical(self):
        game = Benchmark('kuhn')
        exact, projected = {}, {}
        args = (3, 2, 'normalized', 'cfr+', 'D')
        run(game, 42, 'A', *args, lambda row: None, exact)
        run(game, 42, 'D', *args, lambda row: None, projected)
        for key in exact:
            np.testing.assert_array_equal(exact[key], projected[key])

    def test_constructive_resume_without_lp(self):
        game = Benchmark('kuhn')
        cfg = dict(variant='D', width=64, init_bias=.08, seed=42, method='cfr+')
        with TemporaryDirectory() as tmp, patch.object(
                game, 'exact_policy', side_effect=AssertionError('LP invoked')):
            a, b = [Path(tmp) / f'{name}.pt.gz' for name in ('full', 'resume')]
            train(game, cfg, 8, a, lambda _: None)
            train(game, cfg, 4, b, lambda _: None)
            train(game, cfg, 8, b, lambda _: None, resume=True)
            x, y = load(a), load(b)
            for key, tensor in x['net'].items():
                torch.testing.assert_close(tensor, y['net'][key], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
