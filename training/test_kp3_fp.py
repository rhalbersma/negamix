# SPDX-License-Identifier: BSL-1.0
"""Tests for the KP3 first-principles modules (estimators exact or statistical, R0 = R1 parity, audit references)."""
import itertools
import unittest

import numpy as np

from autonomous_kp3 import DEALS, cfv_exact, half_nashconv, probabilities, reference_equilibrium
from kp3_fp import Estimator, Tabular, cfv_by_deal, crossings, external_sampling, run
from kp3_fp_audit import numeric_cfv


def profile(seed=1):
    return probabilities(np.random.default_rng(seed).normal(0, 1, (4, 3, 2)))


class FixedU:
    def __init__(self, u):
        self.u = np.asarray(u, float)[None]

    def random(self, shape):
        return np.broadcast_to(self.u, shape)


class Estimators(unittest.TestCase):
    def test_cfv_by_deal(self):
        s = profile()
        np.testing.assert_allclose(cfv_by_deal(s).mean(0), cfv_exact(s), atol=1e-15)

    def test_cfv_matches_numeric_derivative(self):
        s = profile(2)
        np.testing.assert_allclose(numeric_cfv(s), cfv_exact(s), atol=1e-8)

    def test_external_sampling_exact_expectation(self):
        """Enumerate the deal and all 16 joint opponent/own action draws with their probabilities."""
        s = profile(3)
        tot = np.zeros((4, 3, 2))
        for d in range(6):
            c0, c1 = DEALS[d]
            p_act1 = [s[1, c1, 1], s[2, c1, 1], s[0, c0, 1], s[3, c0, 1]]
            for bits in itertools.product((0, 1), repeat=4):
                w = np.prod([p if b else 1 - p for p, b in zip(p_act1, bits)]) / 6
                u = [1 - 1e-15 if b else 0. for b in bits]
                g, _ = external_sampling(s, np.array([d]), FixedU(u))
                tot += w * g
        np.testing.assert_allclose(tot, cfv_exact(s), atol=1e-12)

    def test_outcome_sampling_statistical(self):
        s = profile(4)
        rng = np.random.default_rng(0)
        for kind in ('S1', 'S3', 'S4'):
            E = Estimator(kind, 20000, .1)
            gs = np.array([E(s, rng)[0] for _ in range(40)])
            z = (gs.mean(0) - cfv_exact(s)) / (gs.std(0) / np.sqrt(len(gs)) + 1e-12)
            self.assertLess(np.abs(z).max(), 5., kind)


class Parity(unittest.TestCase):
    def test_r0_r1_full_width_exact(self):
        from kp3_fp_neural import Neural
        for rule, h in (('mmd', dict(eta=4., alpha=.1, gamma=.05)), ('ohedge', dict(eta=2.)), ('hedge', dict(eta=1.))):
            a = run(Tabular(rule, **h), Estimator('S0'), 200)
            b = run(Neural('R1', rule, reg='all', **h), Estimator('S0'), 200)
            np.testing.assert_allclose(a['current'], b['current'], atol=1e-12)

    def test_r0_r1_sampled_same_stream(self):
        """Same sampling stream: identical until a rounding difference flips a sampled action (chaotic)."""
        from kp3_fp_neural import Neural
        a = run(Tabular('ohedge', eta=1.), Estimator('S3', 64), 100, seed=3)
        b = run(Neural('R1', 'ohedge', eta=1.), Estimator('S3', 64), 100, seed=3)
        np.testing.assert_allclose(a['current'], b['current'], atol=1e-12)


class Metrics(unittest.TestCase):
    def test_crossings(self):
        v = [1, .5, .05, .2, .05] + [.0001] * 40
        c = crossings(v, list(range(len(v))), thresholds=(.1, 1e-3), window=32)
        self.assertEqual(c['0.1']['first'], 2)
        self.assertEqual(c['0.1']['sustained'], 4)
        self.assertEqual(c['0.001']['sustained'], 5)

    def test_units(self):
        self.assertLess(abs(half_nashconv(reference_equilibrium())), 1e-15)
        self.assertAlmostEqual(half_nashconv(np.full((4, 3, 2), .5)), .4583333333333333)


if __name__ == '__main__':
    unittest.main()
