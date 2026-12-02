# SPDX-License-Identifier: BSL-1.0
"""Native depth-limited recursive search against #67's Python reference and #73's backend.

Bitwise: full depth and fixed-profile boundaries reproduce #67 RecursiveCFR (all four strategic arrays and
clocks at rounds 1, 2, 17, 64), the stitched profile and the seat backups; an external LP oracle drives the
native search through #67's equilibrium-mode trajectory. Tolerance: native nested PDCFR+ equilibrium
boundaries against the LP (scalar values and gaps; typed values are equilibrium-selection dependent), the
typed fixed-profile contract, zero-range controls.
"""

import unittest

import numpy as np

from cpp_backend import load as load_cpp
from four_quadrant_cfr import initial, materialized
from generic_neural_tree import best_responses
from native_search import LPOracle, contiguous, external_round, load, uniform
from recursive_depth import Boundary, DepthProblem, PokerAdapter, RecursiveCFR
from run_recursive_depth import problem

ns = load()
TOPOLOGIES = ('procedural', 'materialized')


def reference(name, horizon, mode='profile', blueprint=None):
    game = PokerAdapter(name)
    depth = DepthProblem(game) if horizon == 'full' else problem(game, horizon[1:] if horizon.startswith('d') else horizon)
    p = initial(game.counts, game.width)[0] if blueprint is None else blueprint
    return RecursiveCFR(depth, Boundary(depth, mode, p), p)


def arrays(search):
    s = search.state()
    return s['current'], s['regret'], s['average'], s['innovation']


class FullDepthAndProfile(unittest.TestCase):
    def assert_same(self, run, search):
        for a, b in zip(run.state, arrays(search), strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())
        np.testing.assert_array_equal(run.clock, search.state()['clock'])

    def test_full_depth_and_profile_boundaries_match_recursive_reference(self):
        cases = [('kuhn', 'full'), ('kuhn13', 'full'), ('leduc', 'full'), ('kuhn', 'd1'), ('kuhn', 'd2'),
                 ('kuhn13', 'd1'), ('kuhn13', 'd2'), ('leduc', 'round'), ('leduc', 'd2'), ('leduc', 'd4')]
        for name, horizon in cases:
            for topology in TOPOLOGIES:
                with self.subTest(game=name, horizon=horizon, topology=topology):
                    run = reference(name, horizon)
                    search = ns.Search(name, topology, horizon, 'profile')
                    done = 0
                    for mark in (1, 2, 17, 64):
                        for _ in range(done, mark):
                            run.step()
                        search.advance(mark - done)
                        done = mark
                        self.assert_same(run, search)
                    self.assertEqual(run.strategy().tobytes(), search.stitch(True).tobytes())
                    self.assertEqual(run.strategy(False).tobytes(), search.stitch(False).tobytes())
                    np.testing.assert_array_equal(search.info()['active'], run.problem.active)
                    np.testing.assert_array_equal(search.info()['compatible'], run.problem.compatible)

    def test_ld6_full_depth_matches_cpp_backend(self):
        cpp = load_cpp().Game('ld6', 'procedural')
        info = cpp.info()
        state = [contiguous(x) for x in initial(info['counts'], info['width'])]
        cpp.advance(*state, 0, 3, 'pdcfr+')
        for topology in TOPOLOGIES:
            search = ns.Search('ld6', topology, 'full', 'profile')
            search.advance(3)
            for a, b in zip(state, arrays(search)):
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_fixed_profile_backup_equals_uncut_critic_on_retained_rows(self):
        rng = np.random.default_rng(42)
        for name, horizon in (('kuhn', 'd2'), ('kuhn13', 'd2'), ('leduc', 'round'), ('leduc', 'd3'), ('ld6', 'd4')):
            p = uniform(name)
            p = np.where(p > 0, rng.random(p.shape), 0.)
            p = contiguous(p / p.sum(1, keepdims=True))
            cut = ns.Search(name, 'procedural', horizon, 'profile', blueprint=p)
            full = ns.Search(name, 'materialized', 'full', 'profile', blueprint=p)
            active = cut.info()['active']
            for seat in (0, 1):
                _, q1 = cut.seat_backup(p, seat)
                _, q2 = full.seat_backup(p, seat)
                np.testing.assert_array_equal(q1[active], q2[active])
                _, q3 = ns.counterfactual_values(name, p, seat)
                np.testing.assert_array_equal(q2, q3)
                if name != 'ld6':
                    run = reference(name, horizon, blueprint=p)
                    _, q4 = run.seat_backup(seat, p)
                    self.assertEqual(q4[active].tobytes(), q1[active].tobytes())
                np.testing.assert_allclose(ns.brute_counterfactual_values(name, p, seat), q2, rtol=0, atol=1e-12)

    def test_stitched_exploitability_matches_reference_tree(self):
        for name in ('kuhn13', 'leduc'):
            search = ns.Search(name, 'procedural', 'd2', 'profile')
            search.advance(5)
            p = search.stitch(True)
            tree = materialized(name)
            self.assertEqual(np.asarray(ns.best_responses(name, p)).tobytes(), best_responses(p, tree.data).tobytes())

    def test_typed_contract_reproduces_history_resolved_profile(self):
        for name, horizon in (('kuhn13', 'd2'), ('leduc', 'round'), ('ld6', 'd2')):
            a = ns.Search(name, 'procedural', horizon, 'profile')
            b = ns.Search(name, 'procedural', horizon, 'typed-profile')
            a.advance(9)
            b.advance(9)
            np.testing.assert_allclose(arrays(a)[0], arrays(b)[0], rtol=0, atol=1e-9)
            self.assertGreater(b.work()['boundary_calls'], 0)


class EquilibriumBoundaries(unittest.TestCase):
    def test_external_lp_oracle_reproduces_recursive_equilibrium_mode(self):
        for name, horizon, rounds in (('kuhn', 'd1', 6), ('kuhn13', 'd2', 4), ('leduc', 'round', 2)):
            with self.subTest(game=name, horizon=horizon):
                run = reference(name, horizon, 'equilibrium')
                search = ns.Search(name, 'procedural', horizon, 'external')
                oracle = LPOracle(name, horizon)
                for _ in range(rounds):
                    run.step()
                    external_round(search, oracle)
                for a, b in zip(run.state, arrays(search), strict=True):
                    self.assertEqual(a.tobytes(), b.tobytes())

    def test_nested_pdcfr_matches_lp_scalar_values_and_gaps(self):
        for name, horizon in (('kuhn', 'd1'), ('kuhn13', 'd1'), ('leduc', 'round')):
            search = ns.Search(name, 'procedural', horizon, 'nested', nested_iterations=2000)
            oracle = LPOracle(name, horizon)
            p = uniform(name)
            for seat in (0, 1):
                for item in search.boundary_values(p, seat):
                    request = dict(observation=item['observation'], range0=item['range0'], range1=item['range1'])
                    exact = oracle.solve(request)
                    joint = item['range0'] @ item['mass0']  # sum_h c(h) x_0 x_1
                    self.assertLess(item['gap'], 2e-3)
                    # Seat-0 typed best responses weighted by own range give an upper bound on the value.
                    upper = item['range0'] @ (item['values0'] * item['mass0'])
                    lower = -(item['range1'] @ (item['values1'] * item['mass1']))
                    self.assertLessEqual(lower, exact.value + 1e-9)
                    self.assertGreaterEqual(upper, exact.value - 1e-9)
                    self.assertLess(upper - lower, 2e-3 * joint)

    def test_nested_topologies_agree_and_tolerance_stops_early(self):
        for name, horizon in (('kuhn13', 'd2'), ('leduc', 'd3')):
            p = uniform(name)
            a = ns.Search(name, 'procedural', horizon, 'nested', nested_iterations=24)
            b = ns.Search(name, 'materialized', horizon, 'nested', nested_iterations=24)
            a.advance(3)
            b.advance(3)
            for x, y in zip(arrays(a), arrays(b)):
                self.assertEqual(x.tobytes(), y.tobytes())
            self.assertEqual(a.stitch().tobytes(), b.stitch().tobytes())
            c = ns.Search(name, 'procedural', horizon, 'nested', nested_iterations=4000, nested_tolerance=1e-3,
                          nested_check=8)
            c.boundary_values(p, 0)
            w = c.work()
            self.assertLess(w['nested_iterations'], 4000 * w['nested_solves'])
            self.assertLessEqual(w['nested_gap_max'], 1e-3)


class ZeroRange(unittest.TestCase):
    def test_three_type_control(self):
        info = ns.game_info('three-type')
        enter = next(o for o, path in enumerate(info['paths']) if path == (1,))
        order = None
        values = {}
        for label, r in (('zero', (1., 0., 0.)), ('B', (1 - 1e-6, 1e-6, 0.)), ('C', (1 - 1e-6, 0., 1e-6))):
            probe = ns.nested_solve('three-type', 'd1', enter, np.ones(3), np.ones(1), iterations=64)
            order = probe['channels0']
            x = np.zeros(3)
            x[[order.index(t) for t in range(3)]] = r
            out = ns.nested_solve('three-type', 'd1', enter, x, np.ones(1), iterations=64)
            values[label] = out['values0'][order.index(1)]
        self.assertEqual(values['zero'], 0.)
        self.assertAlmostEqual(values['B'], -1., places=9)
        self.assertAlmostEqual(values['C'], 1., places=9)

    def test_leduc_boundary_scalar_is_continuous_selection_is_not(self):
        info = ns.game_info('leduc')
        obs = next(o for o, path in enumerate(info['paths']) if path == (0, 0, 2))
        base = ns.nested_solve('leduc', 'round', obs, np.ones(3), np.ones(3), iterations=8)
        jack, king = base['channels0'].index(0), base['channels0'].index(2)
        results = []
        for eps in (0., 1e-2, 1e-4):
            r0 = np.zeros(3)
            r0[jack] = 1.
            r0[king] = eps
            out = ns.nested_solve('leduc', 'round', obs, r0, np.ones(3), iterations=2000)
            value = r0 @ out['best0'] / (r0 @ out['mass0'])  # seat-0 best-response value per unit joint mass
            results.append((eps, value, out['values0'][king], out['gap']))
            self.assertLess(out['gap'], 1e-3)
        # The scalar tracks continuously (here: within the solver tolerance); the selected deviation need not.
        self.assertLess(abs(results[0][1] - results[2][1]), 2e-3)


class Provenance(unittest.TestCase):
    def test_compatible_rows_and_resume(self):
        for name, shallow, carried in (('kuhn', 'd2', 3), ('kuhn13', 'd2', 13), ('leduc', 'd2', 0), ('leduc', 'round', 0)):
            old = ns.Search(name, 'procedural', shallow, 'profile')
            old.advance(4)
            new = ns.Search(name, 'procedural', 'full', 'profile')
            rows = new.transfer(old, 'compatible')
            self.assertEqual(len(rows), carried)
            ref = reference(name, shallow)
            for _ in range(4):
                ref.step()
            deep = ref.deepen(DepthProblem(ref.problem.adapter), Boundary(DepthProblem(ref.problem.adapter), 'profile',
                                                                          ref.state[0]), uniform(name), 'compatible')
            for a, b in zip(deep.state, arrays(new)):
                self.assertEqual(a.tobytes(), b.tobytes())
            np.testing.assert_array_equal(deep.clock, new.state()['clock'])
        # S3 hook: deepening one boundary state yields an explicit unbalanced horizon extending the prefix.
        old = ns.Search('leduc', 'procedural', 'd2', 'nested', nested_iterations=8)
        old.advance(2)
        first = old.info()['boundary'][0]['observation']
        cut = ns.deepen_at('leduc', 'd2', first)
        self.assertNotIn(first, cut)
        new = ns.Search('leduc', 'materialized', cut, 'nested', nested_iterations=8)
        self.assertEqual(len(new.transfer(old, 'policy')), 0)
        self.assertTrue(np.all(new.info()['active'][old.info()['active']]))
        new.advance(2)
        self.assertIsNotNone(new.stitch_accumulated())
        self.assertIsNone(ns.Search('leduc', 'procedural', 'd2', 'profile').stitch_accumulated())
        # Exact continuation of the same problem: resume = uninterrupted run, bitwise.
        a = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        a.advance(6)
        b = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        b.advance(3)
        s = b.state()
        c = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        c.set_state(s['current'], s['regret'], s['average'], s['innovation'], s['clock'], s['rounds'])
        c.advance(3)
        for x, y in zip(arrays(a), arrays(c)):
            self.assertEqual(x.tobytes(), y.tobytes())


class CompleteStrategyAverage(unittest.TestCase):
    def test_checkpoint_resume_is_bitwise_including_continuation_average(self):
        for topology in TOPOLOGIES:
            for name, horizon in (('leduc', 'd3'), ('kuhn13', 'd2'), ('ld6', 'd6')):
                rounds = 2 if name == 'ld6' else 6
                kw = dict(nested_iterations=4 if name == 'ld6' else 16)
                a = ns.Search(name, topology, horizon, 'nested', **kw)
                a.advance(rounds)
                b = ns.Search(name, topology, horizon, 'nested', **kw)
                b.advance(rounds // 2)
                s = b.state()
                c = ns.Search(name, topology, horizon, 'nested', **kw)
                c.set_state(s['current'], s['regret'], s['average'], s['innovation'], s['clock'], s['rounds'],
                            evaluator=s['evaluator'], work=s['work'])
                c.advance(rounds - rounds // 2)
                for x, y in zip(arrays(a), arrays(c)):
                    self.assertEqual(x.tobytes(), y.tobytes())
                self.assertEqual(a.stitch_accumulated().tobytes(), c.stitch_accumulated().tobytes())
                self.assertEqual(a.stitch().tobytes(), c.stitch().tobytes())
                self.assertEqual(a.work(), c.work())
                self.assertEqual(a.state()['evaluator'].tobytes(), c.state()['evaluator'].tobytes())

    def test_deployment_sampling_has_no_side_effects(self):
        a = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        b = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        a.advance(6)
        for _ in range(6):
            b.advance(1)
            b.stitch(True)
            b.stitch(False)
            b.stitch_accumulated()
        for x, y in zip(arrays(a), arrays(b)):
            self.assertEqual(x.tobytes(), y.tobytes())
        self.assertEqual(a.work(), b.work())

    def test_continuation_storage_is_every_row_below_the_horizon(self):
        info = ns.game_info('leduc')
        for horizon in ('d1', 'd3', 'round'):
            s = ns.Search('leduc', 'procedural', horizon, 'nested', nested_iterations=4)
            below = len(info['counts']) - s.info()['rows']
            self.assertEqual(s.memory()['continuation_average'], below * info['width'] * 8)

    def test_average_transfer_carries_the_deployed_average(self):
        old = ns.Search('leduc', 'procedural', 'd2', 'nested', nested_iterations=8)
        old.advance(3)
        new = ns.Search('leduc', 'procedural', 'd4', 'nested', nested_iterations=8)
        rows = new.transfer(old, 'average')
        active = new.info()['active']
        self.assertEqual(len(rows), active.sum())
        s, t = old.state(), new.state()
        source = np.where(old.info()['active'][:, None], s['average'], s['continuation_average'])
        np.testing.assert_array_equal(t['average'][active], source[active])
        np.testing.assert_array_equal(t['regret'], 0.)


if __name__ == '__main__':
    unittest.main()
