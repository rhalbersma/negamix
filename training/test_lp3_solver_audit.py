# SPDX-License-Identifier: BSL-1.0
"""Deterministic tests of the LP3 solver audit (docs/lp3-solver-audit.md). Run from training/:
`python -m unittest test_lp3_solver_audit -v` (E0 parity of the search itself: `python -m unittest test_pvb_rl`)."""

import unittest

import numpy as np

from four_quadrant_cfr import exploit
from generic_neural_tree import policy as normalize_rows
from lp3_solver_audit import (Deployer, EquilibriumContinuation, LocalTree, PolicyContinuation, SequenceForm, local_audit,
                              run_search, sampled_quantiles)
from pvb_rl_search import PublicGame, Search
from test_pvb_rl import ExactContinuation, random_policy

GAMES = {}


def game(name):
    if name not in GAMES:
        GAMES[name] = PublicGame(name)
    return GAMES[name]


class Constant:
    """Belief-independent frontier values: the fixed reference game then IS the game PDCFR+ solves."""

    def __init__(self, g, seed):
        self.g = g
        self.v = np.random.default_rng(seed).uniform(-1, 1, (g.N, 2, g.T))

    def __call__(self, obs, ranges):
        return self.v[np.asarray(obs)], np.zeros((len(obs), 2, self.g.T, self.g.A))


def to_global(g, s, rows):
    p = g.uniform()
    for i, gi in enumerate(s.glob):
        p[gi] = rows[i]
    return p


class TestPolicyWeighting(unittest.TestCase):
    def test_average_is_t5_realization_weighted_snapshots(self):
        """The kernel's average == sum_t t^5 * own reach(pi^t) * pi^t (normalized); sampling weights are t^5."""
        g = game('lp3')
        ev = PolicyContinuation(g, random_policy(g, 1))
        r = np.random.default_rng(2).uniform(.2, 1., (2, g.T))
        k = 12
        s, _, pols, _ = run_search(g, 0, r, ev, k)
        np.testing.assert_array_equal(s.weights, [float(t) ** 5 for t in range(1, k + 1)])
        acc = np.zeros_like(pols['average'])
        for t, snap in enumerate(s.snaps, start=1):
            own = s.forward(snap, r)[s.reps, s.seats]
            acc += t ** 5 * own[:, None] * snap
        np.testing.assert_allclose(normalize_rows(acc, s.counts), pols['average'], atol=1e-10)

    def test_sampled_quantiles(self):
        np.testing.assert_array_equal(sampled_quantiles([0., 0., 1.], 8), [2] * 8)
        q = sampled_quantiles(np.ones(4), 8)
        np.testing.assert_array_equal(np.bincount(q, minlength=4), [2, 2, 2, 2])
        w = np.arange(1, 1025, dtype=float) ** 5
        q = sampled_quantiles(w)
        self.assertTrue(np.all(np.diff(q) >= 0))
        self.assertGreater(q.min(), 400)                  # t^5 puts almost no mass on early iterates


class TestLocalGame(unittest.TestCase):
    def test_local_nashconv_equals_global_exploit_at_full_depth(self):
        """Full-depth local game from the root with uniform ranges == the whole game: local NashConv/2 == exploit."""
        for name in ('kuhn', 'lp3'):
            g = game(name)
            s = Search(g, 0, None)
            lt = LocalTree(s)
            rows = random_policy(g, 5)[s.glob]
            local, _ = lt.nashconv(rows, np.ones((2, g.T)), None)
            self.assertAlmostEqual(local, exploit(to_global(g, s, rows), g.tree), places=10)

    def test_fixed_reference_exploitability_decreases_for_exact_pdcfr(self):
        """With belief-independent frontier values the fixed reference game is exact; PDCFR+'s average converges."""
        g = game('lp3')
        r = np.random.default_rng(3).uniform(.2, 1., (2, g.T))
        ev = Constant(g, 4)
        loc = [local_audit(g, 0, r, ev, k)[0] for k in (8, 64, 512)]
        avg = [x['local_average'] for x in loc]
        self.assertGreater(avg[0], avg[1])
        self.assertGreater(avg[1], avg[2])
        self.assertLess(avg[2], 1e-3)
        self.assertEqual(loc[2]['belief_tv_half'] >= 0, True)
        self.assertAlmostEqual(loc[2]['value_drift_tail_max'], 0., places=12)   # constant values: no drift


class TestComposition(unittest.TestCase):
    def test_per_round_sampled_plays_one_iterate_per_subgame(self):
        """ReBeL composition: one T per search, that iterate's rows on every round-1 public state, and the round-2
        root beliefs propagated from that same sampled profile."""
        g = game('lp3')
        dep = Deployer(g, PolicyContinuation(g, random_policy(g, 9)))
        p, cost = dep.deploy_rounds(16, 'sampled', rng=np.random.default_rng(0))
        T = int(np.random.default_rng(0).choice(16, p=np.arange(1, 17.) ** 5 / np.sum(np.arange(1, 17.) ** 5)))
        root = [v for key, v in dep.cache.items() if key[0] == 0][0][0]
        for i, gi in enumerate(root.glob):
            np.testing.assert_array_equal(p[gi], root.snaps[T][i])
        self.assertEqual(cost['depth_limited'], 1)
        for (o, rb, k), (s, _, _) in dep.cache.items():
            np.testing.assert_array_equal(np.frombuffer(rb).reshape(2, g.T), g.bench.inputs(p)[o])


class TestOracles(unittest.TestCase):
    def test_equilibrium_lp_solves_whole_game(self):
        """Sequence-form LP at full depth from the root (uniform ranges) is an exact equilibrium of the game."""
        for name in ('kuhn', 'lp3'):
            g = game(name)
            s = Search(g, 0, None)
            p = SequenceForm(LocalTree(s)).solve(np.ones((2, g.T)))
            self.assertLess(exploit(to_global(g, s, p), g.tree), 1e-8, name)

    def test_equilibrium_oracle_matches_long_pdcfr_at_frontier_pbs(self):
        """Oracle (a) at a frontier PBS: LP profile has zero local NashConv; its values match a long exact PDCFR+
        solve of the same full-depth subgame at the same beliefs."""
        g = game('lp3')
        eq = EquilibriumContinuation(g)
        fo = int(Search(g, 0, 'round').fobs[2])
        r = np.random.default_rng(6).uniform(.1, 1., (2, g.T))
        U, p = eq.solve(fo, r)
        lt = eq.form(fo).lt
        self.assertLess(lt.nashconv(p, r, None)[0], 1e-9)
        s = Search(g, fo, None)
        s.run(ExactContinuation(g, g.uniform()), r, 2000, warm=False, target='avg')
        avg = normalize_rows(s.state[2], s.counts)
        reach = lt.forward(avg, r)
        mass = np.stack([np.bincount(lt.types[lt.roots][:, seat], lt.wchance[lt.roots]
                                     * r[1 - seat, lt.types[lt.roots][:, 1 - seat]], minlength=g.T)
                         for seat in (0, 1)])
        for seat in (0, 1):
            v, _ = lt.values(seat, avg, None, reach, best=True)
            Ub = lt.conditional(seat, v, r)
            np.testing.assert_allclose(Ub[mass[seat] > 0], U[seat][mass[seat] > 0], atol=2e-3)

    def test_policy_continuation_matches_reference_oracle(self):
        g = game('lp3')
        pi = random_policy(g, 7)
        a, b = PolicyContinuation(g, pi), ExactContinuation(g, pi)
        obs = np.asarray(g.levels[2][:5])
        r = np.random.default_rng(8).uniform(0., 1., (len(obs), 2, g.T))
        np.testing.assert_allclose(a(obs, r)[0], b(obs, r)[0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
