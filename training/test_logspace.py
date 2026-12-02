"""Log-space Bayesian propagation: parity, extreme probabilities, impossibility, posterior bound. BSL-1.0."""

from types import SimpleNamespace
import unittest

import numpy as np

from belief_bootstrap_game import Benchmark
from generic_neural_tree import policy
from logspace import (NEG_INF, log_inputs, log_mix, log_posterior, log_ranges, log_softmax_masked,
                      posterior_ratio_bound, safe_log)


def random_policy(game, seed, zeros=False):
    rng = np.random.default_rng(seed)
    counts = game.game.counts
    p = rng.random((len(counts), game.width))*(np.arange(game.width)[None] < counts[:, None])
    if zeros:                                  # exact zeros on some legal actions (pure-strategy rows)
        kill = rng.random(p.shape) < .3
        kill[:, 0] = False
        p[kill] = 0.
    return p/p.sum(1, keepdims=True)


def chain_game(depth, types=3):
    """Synthetic public chain: depth decision states alternating seats, two actions each, every deal possible.
    Observation d+1 follows action 1 at observation d."""
    seat = np.arange(depth + 1) % 2
    parent = np.full((depth + 1, 2), -1)
    parent[1:, 0] = np.arange(depth)
    parent[1:, 1] = 1
    chance = np.full((depth + 1, types, types), 1./types**2)
    rows = [(o, k) for o in range(depth + 1) for k in range(types)]
    row_obs, row_rank = np.array(rows).T
    return SimpleNamespace(seat=seat, parent=parent, channels=types, chance=chance, row_obs=row_obs,
                           row_rank=row_rank, levels=[np.array([d]) for d in range(depth + 1)])


class LeducParity(unittest.TestCase):
    """Where probability space is numerically reliable, both paths agree to rounding."""

    @classmethod
    def setUpClass(cls):
        cls.game = Benchmark('leduc')

    def check(self, p):
        g = self.game
        reach = g.inputs(p)
        log_reach = log_inputs(g, safe_log(p))
        np.testing.assert_allclose(np.exp(log_reach), reach, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(np.isneginf(log_reach), reach == 0)
        joint, total = g.posterior(reach)
        ljoint, log_z, _ = log_posterior(g, log_reach)
        possible = total > 0
        np.testing.assert_array_equal(np.isfinite(log_z), possible)
        np.testing.assert_allclose(ljoint.reshape(len(possible), -1)[possible], joint[possible], rtol=1e-10, atol=1e-300)
        np.testing.assert_allclose(np.exp(log_z[possible]), total[possible], rtol=1e-12)
        self.assertTrue((ljoint[~possible] == 0).all())

    def test_random_strategies(self):
        for seed in range(3):
            self.check(random_policy(self.game, seed))

    def test_exact_zeros_are_minus_infinity(self):
        self.check(random_policy(self.game, 7, zeros=True))

    def test_ranges(self):
        g = self.game
        p = random_policy(g, 11, zeros=True)
        reach = g.inputs(p)
        lr, defined = log_ranges(g, log_inputs(g, safe_log(p)))
        mask = np.stack((g.chance.sum(2) > 0, g.chance.sum(1) > 0), axis=1)
        own = reach*mask
        tot = own.sum(-1, keepdims=True)
        expect = np.divide(own, tot, out=np.zeros_like(own), where=tot > 0)
        np.testing.assert_array_equal(defined, tot[..., 0] > 0)
        np.testing.assert_allclose(np.exp(lr), expect, rtol=1e-10, atol=1e-300)


class ExtremeProbabilities(unittest.TestCase):
    def test_consecutive_rare_actions_beyond_float64(self):
        """Forty consecutive actions of probability 1e-12 for one type: probability space underflows
        (1e-480), log space keeps the exact posterior ratio."""
        depth, T = 80, 3
        g = chain_game(depth, T)
        logp = np.zeros((len(g.row_obs), 2))
        for i, (o, k) in enumerate(zip(g.row_obs, g.row_rank)):
            rare = 1e-12 if k == 0 else .5
            logp[i] = np.log([1 - rare, rare])
        lr = log_inputs(g, logp)
        last = depth
        self.assertTrue(np.isfinite(lr[last]).all())
        np.testing.assert_allclose(lr[last, 0, 0], 40*np.log(1e-12), rtol=1e-12)
        dense_prob = np.exp(lr[last])
        self.assertEqual(dense_prob[0, 0], 0.)                          # what probability space would carry
        joint, log_z, log_joint = log_posterior(g, lr)
        log_ratio = log_joint[last, 0, 1] - log_joint[last, 1, 1]        # type 0 vs type 1 of seat 0
        np.testing.assert_allclose(log_ratio, 40*(np.log(1e-12) - np.log(.5)), rtol=1e-12)
        self.assertEqual(joint[last, 0, 1], 0.)       # unrepresentable in probability space, finite in log space
        self.assertTrue(np.isfinite(log_joint[last]).all())

    def test_long_history_exact_accumulation(self):
        depth, T = 2000, 2
        g = chain_game(depth, T)
        rng = np.random.default_rng(3)
        logp = log_softmax_masked(rng.normal(size=(len(g.row_obs), 2))*5, np.ones((len(g.row_obs), 2), bool))
        lr = log_inputs(g, logp)
        expect = np.zeros((2, T))
        for o in range(depth):
            for k in range(T):
                expect[o % 2, k] += logp[o*T + k, 1]
        np.testing.assert_allclose(lr[depth], expect, rtol=1e-12)

    def test_impossible_is_not_unlikely(self):
        g = chain_game(4, 2)
        logp = np.log(np.full((len(g.row_obs), 2), .5))
        logp[0] = [0., NEG_INF]                                          # type 0 never takes action 1 at obs 0
        logp[1] = [np.log1p(-1e-300), np.log(1e-300)]                    # type 1 almost never
        lr = log_inputs(g, logp)
        self.assertTrue(np.isneginf(lr[1, 0, 0]))
        self.assertTrue(np.isfinite(lr[1, 0, 1]))
        lr_ranges, defined = log_ranges(g, lr)
        self.assertTrue(defined[1, 0])
        np.testing.assert_allclose(np.exp(lr_ranges[1, 0]), [0., 1.])  # the unlikely type carries the range
        logp[1] = [0., NEG_INF]
        lr = log_inputs(g, logp)
        lr_ranges, defined = log_ranges(g, lr)
        self.assertFalse(defined[1, 0])                                  # genuinely impossible: undefined
        joint, log_z, _ = log_posterior(g, lr)
        self.assertTrue(np.isneginf(log_z[1]))
        self.assertTrue((joint[1] == 0).all())                           # flagged, not renormalized

    def test_log_mix(self):
        lp, lq = np.log([1 - 1e-300, 1e-300]), np.log([.3, .7])
        mix = log_mix(lp, lq, 1e-4)
        np.testing.assert_allclose(np.exp(mix), (1 - 1e-4)*np.exp(lp) + 1e-4*np.exp(lq), rtol=1e-14)
        mix = log_mix(np.array([0., NEG_INF]), np.array([NEG_INF, 0.]), 1e-4)
        np.testing.assert_allclose(np.exp(mix), [1 - 1e-4, 1e-4], rtol=1e-14)
        self.assertTrue(np.isneginf(log_mix(np.array([NEG_INF]), np.array([NEG_INF]), .5)[0]))


class PosteriorBound(unittest.TestCase):
    def test_history_reach_error_bound_and_tightness(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n, delta = rng.integers(2, 12), rng.uniform(0, 3)
            mass = rng.random(n)*np.exp(rng.normal(size=n)*20)
            err = rng.uniform(-delta, delta, size=n)
            exact, pred = mass/mass.sum(), mass*np.exp(err)/(mass*np.exp(err)).sum()
            lo, hi = posterior_ratio_bound(delta)
            r = pred/exact
            self.assertTrue((r >= lo*(1 - 1e-12)).all() and (r <= hi*(1 + 1e-12)).all())
        mass = np.array([1e-12, 1., 1.])
        err = np.array([.5, -.5, -.5])
        pred = mass*np.exp(err)/(mass*np.exp(err)).sum()
        self.assertGreater((pred/(mass/mass.sum()))[0], .999*posterior_ratio_bound(.5)[1])

    def test_per_player_errors_double_the_bound(self):
        """Each player's per-type log-reach error <= delta: the joint obeys exp(+-4 delta), and that is attained."""
        delta = .3
        a, b = np.array([1e-12, 1.]), np.array([1e-12, 1.])
        x, y = np.array([delta, -delta]), np.array([delta, -delta])
        exact = np.outer(a, b)
        pred = np.outer(a*np.exp(x), b*np.exp(y))
        ratio = (pred/pred.sum())/(exact/exact.sum())
        self.assertGreater(ratio[0, 0], .999*np.exp(4*delta))
        self.assertLessEqual(ratio[0, 0], np.exp(4*delta)*(1 + 1e-12))


if __name__ == '__main__':
    unittest.main()
