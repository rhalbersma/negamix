# SPDX-License-Identifier: BSL-1.0
"""Deterministic tests of the PVB RL reboot (docs/pvb-rl-reboot.md section 7). Run from training/:
`python -m unittest test_pvb_rl -v`."""

import copy
import unittest
from unittest import mock

import numpy as np
import torch

from belief_bootstrap_game import values as history_values
from cfr_optimizer import SCHEDULES, advance, state_from
from pvb_rl_loop import FrozenEvaluator, MODELS, batch, fit, losses, make_optimizer, play, parser
from pvb_rl_search import NATIVE, PublicGame, Search

GAMES = {}


def game(name):
    if name not in GAMES:
        GAMES[name] = PublicGame(name)
    return GAMES[name]


def random_policy(g, seed):
    rng = np.random.default_rng(seed)
    p = np.zeros((len(g.counts), g.width))
    for i, n in enumerate(g.counts):
        p[i, :n] = rng.dirichlet(np.ones(n))
    return p


class ExactContinuation:
    """Test-only oracle evaluator: exact conditional continuation values of a fixed policy `pi` below each
    frontier public state, conditioned on the ranges the search passes (policy output: pi's rows)."""

    def __init__(self, g, pi):
        self.g, self.pi = g, pi
        self.v = history_values(pi, g.tree)

    def __call__(self, obs, ranges):
        g = self.g
        out = np.zeros((len(obs), 2, g.T))
        pol = np.zeros((len(obs), 2, g.T, g.A))
        for j, o in enumerate(obs):
            num, den = np.zeros((2, g.T)), np.zeros((2, g.T))
            for h, a, b in g.roots[int(o)]:
                t = (a, b)
                for s in (0, 1):
                    m = g.chance[h] * ranges[j, 1 - s, t[1 - s]]
                    num[s, t[s]] += m * (1 - 2 * s) * self.v[h]
                    den[s, t[s]] += m
            out[j] = np.divide(num, den, out=np.zeros_like(num), where=den > 0) / g.scale
            for k in range(g.T):
                gi = g.info_of.get((int(o), k))
                if gi is not None:
                    pol[j, g.obs_seat[o], k] = self.pi[gi]
        return out, pol


class Uniform:
    def __init__(self, g):
        self.g = g

    def __call__(self, obs, ranges):
        g = self.g
        pol = np.zeros((len(obs), 2, g.T, g.A))
        for j, o in enumerate(obs):
            pol[j, :, :, :] = g.bench.legal[o] / g.bench.legal[o].sum()
        return np.zeros((len(obs), 2, g.T)), pol


class TestSolver(unittest.TestCase):
    def test_full_depth_traversal_parity(self):
        """depth=None search from the root == the existing full-tree PDCFR+ (cfr_optimizer.advance)."""
        for name in ('pennies', 'rps', 'perturbed', 'kuhn', 'lp3'):
            g = game(name)
            s = Search(g, 0, None)
            self.assertTrue(s.full_depth)
            k = 6
            res = s.run(Uniform(g), np.ones((2, g.T)), k, warm=False, kernel='numba')
            state = state_from(g.uniform(), regret_mass=0.)
            advance(state, g.tree, SCHEDULES['pdcfr+'], 0, k)
            for i, gi in enumerate(s.glob):
                np.testing.assert_allclose(s.state[0][i], state[0][gi], atol=1e-12, err_msg=name)
                np.testing.assert_allclose(s.state[2][i], state[2][gi], atol=1e-12, rtol=1e-12, err_msg=name)

    @unittest.skipIf(NATIVE is None, 'negamix_cpp not built')
    def test_pdcfr_retained_negative_regret_bookkeeping(self):
        """C++ retained kernel (nu=1) vs numba clipped control inside depth-limited searches: bitwise equal play,
        [R~]+ == clipped regret, and negative regret actually carried."""
        negative = 0
        for name, d in (('kuhn', 1), ('lp3', 1), ('lp3', 2), ('rps', 1)):
            g = game(name)
            ev = ExactContinuation(g, random_policy(g, 3))
            for o in (0, int(g.levels[1][0]) if len(g.levels) > 1 else 0):
                r = np.random.default_rng(o).uniform(.2, 1., (2, g.T))
                s = Search(g, o, d)
                s.run(ev, r, 12, warm=True, kernel='native', check=True)
                for row in s.check_log:
                    self.assertTrue(row['policy'] and row['regret'] and row['average'] and row['innovation'],
                                    (name, o, row))
                negative += sum(row['negative'] for row in s.check_log)
        self.assertGreater(negative, 0)


class TestBackup(unittest.TestCase):
    def test_depth1_backup_and_target_consistency(self):
        """With exact continuation values of pi below the frontier, the depth-1 root record equals the exact
        conditional values of pi' = (search rows at the root step, pi elsewhere), and its policy rows are pi'."""
        for name in ('kuhn', 'lp3'):
            g = game(name)
            pi = random_policy(g, 1)
            ev = ExactContinuation(g, pi)
            for o in (0, int(g.levels[1][0])):
                ranges = g.bench.inputs(pi)[o]
                s = Search(g, o, 1)
                self.assertFalse(s.full_depth)
                res = s.run(ev, ranges, 5, warm=True)
                pi2 = pi.copy()
                for gi, row in res.sigma.items():
                    pi2[gi] = row
                exact = g.bench.targets(pi2).conditional[..., 0]
                rec = [r for r in res.records if r['obs'] == o][0]
                np.testing.assert_allclose(rec['values'][rec['vmask']], exact[o][rec['vmask']], atol=1e-12)
                for k in np.flatnonzero(rec['pmask']):
                    np.testing.assert_array_equal(rec['policy'][k], pi2[g.info_of[(o, int(k))]])

    def test_zero_iterations_reproduce_prior(self):
        g = game('kuhn')
        pi = random_policy(g, 2)
        res = Search(g, 0, 1).run(ExactContinuation(g, pi), np.ones((2, g.T)), 0, warm=True)
        self.assertTrue(res.stats['prior_equals_played'])
        res = Search(g, 0, 1).run(ExactContinuation(g, pi), np.ones((2, g.T)), 1, warm=True)
        self.assertFalse(res.stats['prior_equals_played'])

    def test_belief_and_reach_propagation(self):
        """Frontier range factors == Benchmark's exact level-by-level reach of the same policy (root ranges ones)."""
        g = game('lp3')
        pi = random_policy(g, 4)
        s = Search(g, 0, 2)
        reach = s.forward(np.array([pi[gi] for gi in s.glob]), np.ones((2, g.T)))
        fr = s.frontier_ranges(reach)
        ref = g.bench.inputs(pi)[s.fobs] * g.type_mask[s.fobs]
        np.testing.assert_allclose(fr, ref, atol=1e-15)

    def test_terminal_payoff_perspective(self):
        """Matrix: full-depth record values are x'Ay for the row player and its negation for the column player."""
        g = game('perturbed')
        res = Search(g, 0, 1).run(Uniform(g), np.ones((2, g.T)), 7, warm=False)
        a = np.array([[0., -3., 3.], [3., 0., -1.], [-3., 1., 0.]]) / 6 + .5
        x = res.sigma[g.info_of[(0, 0)]]
        y = res.sigma[g.info_of[(1, 0)]]
        v = x @ a @ y
        recs = {r['obs']: r for r in res.records}
        self.assertAlmostEqual(recs[0]['values'][0, 0] * g.scale, v, places=12)
        self.assertAlmostEqual(recs[1]['values'][1, 0] * g.scale, -v, places=12)


class TestNetworkAndRecords(unittest.TestCase):
    def test_legal_masking(self):
        g = game('lp3')
        model = MODELS['nnue'](g, 0)
        with torch.no_grad():
            out = model(np.arange(g.N), np.ones((g.N, 2, g.T)) / g.T)
        illegal = ~torch.from_numpy(g.bench.legal)[:, None, None, :].expand_as(out['policy'])
        self.assertEqual(float(out['policy'][illegal].abs().max()), 0.)
        self.assertTrue((~g.bench.legal).any())
        ev = FrozenEvaluator(model)
        for o in range(0, g.N, 7):
            res = Search(g, o, 1).run(ev, np.ones((2, g.T)), 3)
            for gi, row in res.sigma.items():
                n = g.counts[gi]
                self.assertEqual(float(np.abs(row[n:]).sum()), 0.)
                self.assertAlmostEqual(float(row[:n].sum()), 1., places=12)

    def test_frozen_network_search(self):
        g = game('kuhn')
        model = MODELS['nnue'](g, 0)
        ev = FrozenEvaluator(model)
        snap = copy.deepcopy(list(ev.model.parameters()))
        r1 = Search(g, 0, 1).run(ev, np.ones((2, g.T)), 4)
        cfg = parser().parse_args(['--out', '/dev/null', '--fit-steps', '3'])
        rng = np.random.default_rng(0)
        recs = []
        for _ in range(4):
            recs.extend(play(g, ev, cfg, rng, {}))
        fit(model, recs, cfg, make_optimizer('adam', model.parameters(), 1e-2))
        for x, y in zip(snap, ev.model.parameters()):
            self.assertTrue(torch.equal(x, y))
        r2 = Search(g, 0, 1).run(ev, np.ones((2, g.T)), 4)
        for gi in r1.sigma:
            np.testing.assert_array_equal(r1.sigma[gi], r2.sigma[gi])

    def test_internal_node_provenance(self):
        g = game('kuhn')
        pi = random_policy(g, 5)
        ev = ExactContinuation(g, pi)
        res1 = Search(g, 0, 1).run(ev, np.ones((2, g.T)), 4)
        self.assertEqual([r['kind'] for r in res1.records], ['root'])
        s = Search(g, 0, 2)
        res2 = s.run(ev, np.ones((2, g.T)), 4)
        kinds = {r['obs']: r for r in res2.records}
        self.assertEqual(kinds[0]['kind'], 'root')
        for o in (1, 2):
            r = kinds[o]
            self.assertEqual(r['kind'], 'internal')
            self.assertEqual(r['provenance']['depth_below_root'], 1)
            self.assertIsNone(r['outcome'])
            sig = np.array([res2.sigma[gi] for gi in s.glob])
            ref = s._obs_ranges([o], s.forward(sig, np.ones((2, g.T))))[0]
            np.testing.assert_array_equal(r['ranges'], ref)
        for f in s.fobs:          # frontier states are evaluations, never targets
            self.assertNotIn(int(f), kinds)
        self.assertTrue(kinds[0]['neural'])

    def test_learner_observer_isolation(self):
        """Self-play, search and fitting never touch exact best responses, exploitability or exact targets."""
        g = game('kuhn')
        model = MODELS['nnue'](g, 1)
        cfg = parser().parse_args(['--out', '/dev/null', '--fit-steps', '2', '--depth-play', '1'])
        boom = mock.Mock(side_effect=AssertionError('observer reached from the learner'))
        with mock.patch('generic_neural_tree.best_responses', boom), \
                mock.patch('four_quadrant_cfr.exploit', boom), mock.patch('pvb_rl_loop.exploit', boom), \
                mock.patch.object(type(g.bench), 'targets', boom), \
                mock.patch.object(type(g.bench), 'posterior', boom):
            ev = FrozenEvaluator(model)
            recs = []
            rng = np.random.default_rng(0)
            for _ in range(3):
                recs.extend(play(g, ev, cfg, rng, {}))
            fit(model, recs, cfg, make_optimizer('adam', model.parameters(), 1e-3))
        self.assertTrue(all(np.isfinite(float(v)) for v in losses(model, batch(recs)).values()))


if __name__ == '__main__':
    unittest.main()
