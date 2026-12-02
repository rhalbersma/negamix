"""Tests for factorized log beliefs. SPDX-License-Identifier: BSL-1.0."""

import itertools
import unittest

import numpy as np

from ld6_incremental_belief import LogFactor, posterior, posterior_tv, root, successor


class IncrementalBeliefTests(unittest.TestCase):
    def test_exact_fresh_roll_and_zero_support(self):
        exact = root('exact')
        after_claim = successor((), 1, exact, [0., .1, .2, .4, .5, 1.], 'exact')
        after_accept = successor((1,), 'accept', after_claim, [.2], 'exact')
        after_claim2 = successor((1, 0), 2, after_accept, np.arange(6) / 5, 'exact')
        expected = np.outer([0., .1, .2, .4, .5, 1.], np.arange(6) / 5)
        p, q = posterior(after_claim2)
        np.testing.assert_allclose(np.outer(p, q), expected / expected.sum(), atol=2e-16)
        dead = successor((1,), 'accept', after_claim, [0.], 'adaptive')
        self.assertEqual(sum(p.sum() for p in posterior(dead)), 0.)

    def test_clipping_and_wide_and_float_escape(self):
        # Reveal two tiny entries by conditioning out the dominant one.
        for mode, expected in [('clipped', .5), ('adaptive', 1 / (1 + np.exp(-10))),
                               ('fine', 1 / (1 + np.exp(-10)))]:
            x = LogFactor.encode(np.array([0., -80., -90., -np.inf]), mode)
            np.testing.assert_array_equal(x.live(), [True, True, True, False])
            out = x.observe([0., 1., 1., 1.], mode).probability()
            self.assertAlmostEqual(out[1], expected)
        for mode in ('fine', 'adaptive'):
            x = LogFactor.encode(np.array([0., -9000., -9010.]), mode)
            self.assertEqual(x.values.dtype, np.dtype(float))
            self.assertTrue(x.live().all())  # exp(-9000) underflows, its support survives.
            self.assertAlmostEqual(x.observe([0., 1., 1.], mode).probability()[1],
                                   1 / (1 + np.exp(-10)))

    def test_error_bound_with_repeated_observations_and_conditioning(self):
        rng = np.random.default_rng(815)
        for mode, trial in itertools.product(('adaptive', 'fine'), range(128)):
            x = root('exact')
            y = root(mode)
            path = ()
            for j in range(10):
                action = 'accept' if j % 2 else j // 2 + 1
                actor = (len(path) + 1) // 2 % 2
                n = x[actor].values.size
                ll = np.exp(-rng.uniform(0, 675, size=n) if trial % 2 else -rng.uniform(0, 1, size=n))
                ll[rng.random(n) < .3] = 0.
                x = successor(path, action, x, ll, 'exact')
                y = successor(path, action, y, ll, mode)
                for a, b in zip(x, y):
                    live = a.live()
                    np.testing.assert_array_equal(live, b.live())
                    if live.any():
                        self.assertLessEqual(np.ptp(a.logs()[live] - b.logs()[live]), b.error + 1e-10)
                bound = np.tanh(sum(b.error for b in y) / 4)
                self.assertLessEqual(posterior_tv(posterior(x), posterior(y)), bound + 1e-10)
                path += (0 if action == 'accept' else action,)

    def test_sharp_posterior_bound(self):
        for d in (.1, 1., 10.):
            p = 1. / (1. + np.exp(d / 2))
            left = np.array([p, 1. - p])
            right = np.array([1. - p, p])
            self.assertAlmostEqual(posterior_tv((left, np.ones(1)), (right, np.ones(1))),
                                   np.tanh(d / 4))
