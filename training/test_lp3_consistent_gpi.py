# SPDX-License-Identifier: BSL-1.0
"""Deterministic tests of the LP3 consistent-GPI step (docs/lp3-consistent-gpi.md). Run from training/:
`python -m unittest test_lp3_consistent_gpi -v`.

Phase 1: per-round (ReBeL) composition inside autonomous self-play: one search per betting round, beliefs
propagated from the exact deployed profile, the sampled iterate held for the whole round, provenance per record.
Phase 2: the search-generated best-response value target for zero-range types."""

import unittest
from unittest import mock

import numpy as np

import pvb_rl_loop
from lp3_solver_audit import Deployer, LocalTree
from pvb_rl_loop import FrozenEvaluator, MODELS, batch, deploy, losses, parser, play
from pvb_rl_search import PublicGame, Search
from test_pvb_rl import ExactContinuation, random_policy

GAMES = {}


def game(name):
    if name not in GAMES:
        GAMES[name] = PublicGame(name)
    return GAMES[name]


def cfg_for(*extra):
    return parser().parse_args(['--out', '/dev/null', '--game', 'lp3', '--model', 'nnue', '--depth-play', 'round',
                                '--iterations', '6', '--cold', '--target', 'avg', *extra])


class RecordingSearch:
    """Wraps Search.run to keep (root_obs, root ranges, result, search object) of every self-play search."""

    def __init__(self):
        self.calls = []
        self.orig = Search.run

    def __call__(self, s, evaluator, ranges, *a, **kw):
        res = self.orig(s, evaluator, ranges, *a, **kw)
        self.calls.append((s.root_obs, np.array(ranges, copy=True), res, s))
        return res


def selfplay(cfg, games=6, seed=0):
    g = game('lp3')
    ev = FrozenEvaluator(MODELS['nnue'](g, 3))
    rec = RecordingSearch()
    rng = np.random.default_rng(seed)
    out = []
    with mock.patch.object(Search, 'run', lambda s, *a, **kw: rec(s, *a, **kw)):
        for _ in range(games):
            trace, stats = [], {}
            n0 = len(rec.calls)
            records = play(g, ev, cfg, rng, stats, trace=trace)
            out.append((trace, rec.calls[n0:], records, stats))
    return g, out


class TestPerRoundSelfPlay(unittest.TestCase):
    def test_one_search_per_round_and_beliefs_from_deployed_profile(self):
        """compose=round: one search per betting round reached; every played row is the round search's deployed
        (average) row; the round-2 search's root ranges are the product of the round-1 deployed rows along the
        actual action sequence, for every type of both seats (not only the dealt ones)."""
        g, games = selfplay(cfg_for('--compose', 'round'))
        for trace, calls, records, stats in games:
            steps = [x for x in trace if 'obs' in x]
            rounds = sorted({int(g.obs_round[x['obs']]) for x in steps})
            self.assertEqual(len(calls), len(rounds))
            self.assertEqual([int(g.obs_round[c[0]]) for c in calls], rounds)
            ranges = np.ones((2, g.T))
            traj = trace[-1]['trajectory']
            seen = set()
            for (o, actor, typ, a), x in zip(traj, steps):
                idx = x['search_id'] - steps[0]['search_id']
                root_obs, root_ranges, res, _ = calls[idx]
                if idx not in seen:               # first step of a round: the search root, with propagated beliefs
                    seen.add(idx)
                    self.assertEqual(root_obs, o)
                    np.testing.assert_array_equal(root_ranges, ranges)
                np.testing.assert_array_equal(x['ranges'], ranges)
                gi = g.info_of[(o, typ)]
                np.testing.assert_array_equal(x['row'], res.average[gi][:len(x['row'])])
                for k in range(g.T):
                    gk = g.info_of.get((o, k))
                    if gk is not None:
                        ranges[actor, k] *= res.average[gk][a]

    def test_sampled_iterate_held_for_the_round(self):
        """play=sampled, compose=round: one T per round search, and pi^T's rows are played on EVERY public state
        of that round (not re-drawn per step, not the average)."""
        g, games = selfplay(cfg_for('--compose', 'round', '--play', 'sampled'), games=8, seed=1)
        held = 0
        for trace, calls, records, stats in games:
            steps = [x for x in trace if 'obs' in x]
            traj = trace[-1]['trajectory']
            by_search = {}
            for (o, actor, typ, a), x in zip(traj, steps):
                _, _, res, s = calls[x['search_id'] - steps[0]['search_id']]
                T = res.stats['sampled_T']
                self.assertGreaterEqual(T, 1)
                gi = g.info_of[(o, typ)]
                np.testing.assert_array_equal(x['row'], s.snaps[T - 1][s.local[gi]][:len(x['row'])])
                by_search.setdefault(x['search_id'], set()).add(o)
            held += sum(len(v) > 1 for v in by_search.values())
        self.assertGreater(held, 0)        # at least one round had >1 public step under one sampled iterate

    def test_per_step_ablation_searches_every_public_step(self):
        """compose=step (the #156 arm, kept as ablation): a fresh search at every new public depth."""
        g, games = selfplay(cfg_for('--compose', 'step', '--play', 'sampled'), games=4)
        for trace, calls, records, stats in games:
            steps = [x for x in trace if 'obs' in x]
            self.assertEqual(len(calls), len({int(g.depth[x['obs']]) for x in steps}))

    def test_provenance_tags(self):
        for compose, playmode, label in (('round', 'chosen', 'average'), ('round', 'sampled', 'sampled-iterate'),
                                         ('step', 'sampled', 'sampled-iterate')):
            g, games = selfplay(cfg_for('--compose', compose, '--play', playmode), games=2)
            for trace, calls, records, stats in games:
                self.assertTrue(records)
                ids = {r['provenance']['search_id'] for r in records}
                self.assertEqual(len(ids), len(calls))
                for r in records:
                    pv = r['provenance']
                    self.assertEqual(pv['composition'], f'per-{compose}')
                    self.assertEqual(pv['deployed'], label)
                    self.assertEqual(pv['sampled_T'] >= 1, playmode == 'sampled')


class TestDeployment(unittest.TestCase):
    def test_round_deployment_matches_audit_deployer(self):
        """pvb_rl_loop.deploy('round', 'average') equals the audited lp3_solver_audit.Deployer.deploy_rounds."""
        g = game('lp3')
        ev = FrozenEvaluator(MODELS['nnue'](g, 5))
        cfg = cfg_for('--iterations', '8')
        p, cost = deploy(g, ev, cfg, 'round', 'average')
        q, qcost = Deployer(g, ev).deploy_rounds(8, 'average')
        np.testing.assert_allclose(p, q, rtol=0, atol=1e-12)
        self.assertEqual(cost['searches'], qcost['searches'])     # 1 depth-limited + 15 round-2 subgame roots
        self.assertEqual(qcost['depth_limited'], 1)
        ps, pa, _ = pvb_rl_loop.search_policy(g, ev, cfg)
        pstep, _ = deploy(g, ev, cfg, 'step', 'chosen')
        np.testing.assert_array_equal(ps, pstep)


class TestValueTarget(unittest.TestCase):
    def test_best_response_values_match_audit_and_bound_policy_values(self):
        """Search.best_response_backup equals the audited infoset best response (LocalTree.values(best=True));
        br values >= policy values for every type; br0 changes only zero-range own types."""
        g = game('lp3')
        ev = ExactContinuation(g, random_policy(g, 2))
        ranges = np.random.default_rng(4).uniform(.2, 1., (2, g.T))
        ranges[0, 1] = 0.                          # a zero-range own type for seat 0
        s = Search(g, 0, 'round')
        res = s.run(ev, ranges, 16, warm=False, target='avg', value_target='br0')
        avg = np.array([res.average[gi] for gi in s.glob])
        reach = s.forward(avg, ranges)
        U = s.evaluate_frontier(ev, reach)
        lt = LocalTree(s)
        lreach = lt.forward(avg, ranges)
        for seat in (0, 1):
            vb = s.best_response_backup(seat, avg, reach, U)
            vref, _ = lt.values(seat, avg, U, lreach, best=True)
            root = s.roots
            np.testing.assert_allclose(vb[root], vref[lt.roots], atol=1e-10)
        zero_seen = False
        res_b = s.run(ev, ranges, 16, warm=False, target='avg', value_target='backup')
        for r0, rb in zip(res.records, res_b.records):
            self.assertEqual(r0['obs'], rb['obs'])
            zero = r0['ranges'] <= 0.
            np.testing.assert_array_equal(r0['values'][~zero], rb['values'][~zero])
            np.testing.assert_array_equal(r0['values'][zero], r0['values_br'][zero])
            m = rb['vmask']
            self.assertTrue(np.all(r0['values_br'][m] >= rb['values'][m] - 1e-12))
            zero_seen |= bool((zero & m).any())
        self.assertTrue(zero_seen)

    def test_br_equals_policy_value_for_positive_range_at_equilibrium(self):
        """At a (near-)exact equilibrium of a full-depth subgame, the best-response CFV equals the profile's CFV
        for every positive-range type (the contract's positive-range clause); zero-range types may differ."""
        g = game('kuhn')
        ranges = np.ones((2, g.T))
        s = Search(g, 0, None)
        res = s.run(ExactContinuation(g, g.uniform()), ranges, 4000, warm=False, target='avg', value_target='br0')
        root = [r for r in res.records if r['kind'] == 'root'][0]
        m = root['vmask'] & (root['ranges'] > 0)
        np.testing.assert_allclose(root['values_br'][m], root['values'][m], atol=2e-3)

    def test_lambda_outcome_override(self):
        g, games = selfplay(cfg_for('--compose', 'round'), games=2)
        recs = [r for _, _, records, _ in games for r in records]
        self.assertTrue(any(r['outcome'] is not None for r in recs))
        self.assertEqual(pvb_rl_loop.lambdas(cfg_for('--lambda-outcome', '0'))['outcome'], 0.)
        self.assertEqual(pvb_rl_loop.lambdas(cfg_for())['outcome'], pvb_rl_loop.LAMBDAS['outcome'])
        self.assertTrue(np.isfinite(float(losses(MODELS['nnue'](g, 0), batch(recs))['outcome'].detach())))


if __name__ == '__main__':
    unittest.main()
