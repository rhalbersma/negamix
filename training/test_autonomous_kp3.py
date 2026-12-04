# SPDX-License-Identifier: BSL-1.0
"""KP3 autonomous self-play: estimator unbiasedness by exact enumeration (tests only), simulator law, observers."""
import itertools
import unittest

import numpy as np

from autonomous_kp3 import (DEALS, OWNER, audit_half_nashconv, belief_counts, cfv_exact, half_nashconv,
                            os_estimate, own_reach, probabilities, reference_equilibrium, sampled_weights,
                            simulate)


def episodes():
    """All (deal, obs, act, pay) episodes of KP3 (enumeration: tests only)."""
    out = []
    for d in DEALS:
        show = 1. if d[0] > d[1] else -1.
        for a0 in (0, 1):
            for a1 in (0, 1):
                if a0 == 0 and a1 == 1:
                    for a2 in (0, 1):
                        out.append((d, (0, 1, 3), (a0, a1, a2), -1. if a2 == 0 else 2 * show))
                elif a0 == 0:
                    out.append((d, (0, 1, -1), (a0, a1, -1), show))
                else:
                    out.append((d, (0, 2, -1), (a0, a1, -1), 1. if a1 == 0 else 2 * show))
    return out


def prob(ep, p):
    d, o, a, _ = ep
    x = 1. / 6
    for oo, aa in zip(o, a):
        if oo >= 0:
            x *= p[oo, d[OWNER[oo]], aa]
    return x


def expectation(fn, played):
    tot = None
    for ep in episodes():
        d, o, a, u = ep
        val = fn(np.array([d]), np.array([o]), np.array([a]), np.array([u]))
        tot = prob(ep, played) * val if tot is None else tot + prob(ep, played) * val
    return tot


def fixture(seed, zero=False):
    rng = np.random.default_rng(seed)
    s = probabilities(rng.normal(0, 1.5, size=(4, 3, 2)))
    q = .7 * s + .3 * probabilities(rng.normal(size=(4, 3, 2)))
    if zero:
        s[0, 1] = (1., 0.)                       # a zero-probability target action, still sampled by q
    return s, q


class EstimatorTest(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        s, q = fixture(0)
        self.assertAlmostEqual(sum(prob(ep, q) for ep in episodes()), 1., places=14)

    def test_unbiased_without_baseline(self):
        for seed in range(6):
            for zero in (False, True):
                s, q = fixture(seed, zero)
                Eg = expectation(lambda d, o, a, u: os_estimate(d, o, a, u, s, q, np.zeros((4, 3)))[0], q)
                np.testing.assert_allclose(Eg, cfv_exact(s), atol=1e-14, rtol=0)

    def test_baseline_shifts_by_action_independent_constant(self):
        s, q = fixture(3)
        b = np.random.default_rng(9).normal(size=(4, 3))
        Eg = expectation(lambda d, o, a, u: os_estimate(d, o, a, u, s, q, b)[0], q)
        v = cfv_exact(s)
        shift = Eg - v
        np.testing.assert_allclose(shift[..., 0], shift[..., 1], atol=1e-14, rtol=0)
        # the constant is -b(I) x(I), x(I) = pi_c(I) pi_-i^sigma(I)
        opp = np.ones((4, 3)) / 3
        opp[1] = [s[0, [c for c in range(3) if c != k], 0].sum() / 6 for k in range(3)]
        opp[2] = [s[0, [c for c in range(3) if c != k], 1].sum() / 6 for k in range(3)]
        opp[3] = [s[1, [c for c in range(3) if c != k], 1].sum() / 6 for k in range(3)]
        np.testing.assert_allclose(shift[..., 0], -b * opp, atol=1e-14, rtol=0)

    def test_sampled_average_weight_expectation(self):
        s, q = fixture(4)
        E = expectation(lambda d, o, a, u: sampled_weights(d, o, a, s, q)[1], q)
        np.testing.assert_allclose(E, own_reach(s) / 3, atol=1e-14, rtol=0)
        V = expectation(lambda d, o, a, u: sampled_weights(d, o, a, s, q)[0], q)
        self.assertAlmostEqual(V[0].sum(), 1., places=14)

    def test_simulator_law(self):
        s, q = fixture(5)
        n = 1 << 18
        d, o, a, u = simulate(q, np.random.default_rng(7), n)
        keys = {}
        for i in range(n):
            k = (tuple(d[i]), tuple(o[i]), tuple(a[i]))
            keys[k] = keys.get(k, 0) + 1
        from scipy.stats import chisquare
        eps = episodes()
        exp = np.array([prob(ep, q) for ep in eps]) * n
        obs = np.array([keys.get((tuple(ep[0]), tuple(ep[1]), tuple(ep[2])), 0) for ep in eps])
        self.assertEqual(obs.sum(), n)
        self.assertGreater(chisquare(obs, exp).pvalue, 1e-4)
        for ep in eps:                          # payoffs match the enumerated rules
            m = (d[:, 0] == ep[0][0]) & (d[:, 1] == ep[0][1]) & (o == ep[1]).all(1) & (a == ep[2]).all(1)
            if m.any():
                self.assertTrue(np.all(u[m] == ep[3]))

    def test_monte_carlo_matches_exact(self):
        s, q = fixture(6)
        g, st = os_estimate(*simulate(q, np.random.default_rng(3), 1 << 20), s, q, np.zeros((4, 3)))
        np.testing.assert_allclose(g, cfv_exact(s), atol=6e-3)
        self.assertTrue(0 < st['ess_fraction'] <= 1)

    def test_belief_counts_are_sampled_deals(self):
        d, o, a, u = simulate(fixture(1)[1], np.random.default_rng(2), 1000)
        J = belief_counts(d, o)
        self.assertEqual(J[0].sum(), 1000)
        self.assertTrue(np.all(J[:, [0, 1, 2], [0, 1, 2]] == 0))


class ObserverTest(unittest.TestCase):
    def test_equilibrium_and_independent_audit(self):
        for alpha in (0., 1. / 6, 1. / 3):
            self.assertLess(abs(half_nashconv(reference_equilibrium(alpha))), 1e-15)
        for seed in range(5):
            s = probabilities(np.random.default_rng(seed).normal(size=(4, 3, 2)))
            self.assertAlmostEqual(half_nashconv(s), audit_half_nashconv(s), places=14)


if __name__ == '__main__':
    unittest.main()
