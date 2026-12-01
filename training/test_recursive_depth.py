"""Differential and reach-semantics tests. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import initial, materialized
from pinned_root_oracle import PinnedOracle
from probe_recursive_leaf import small_game
from recursive_leaf_oracle import ContinuationLP
from recursive_depth import Boundary, DepthProblem, PokerAdapter, RecursiveCFR, Work
from run_recursive_depth import problem


class RecursiveDepthTests(unittest.TestCase):
    def test_exact_full_depth_matches_four_arrays(self):
        for name in ('kuhn', 'kuhn13', 'leduc'):
            with self.subTest(game=name):
                game = PokerAdapter(name)
                chart = materialized(name)
                mapping = np.array([game.game.indices[tuple(group)] for group in chart.groups])
                depth = DepthProblem(game)
                state = initial(game.counts, game.width)
                run = RecursiveCFR(depth, Boundary(depth, 'profile', state[0]), state[0])
                exact = initial(chart.counts, chart.data[-1])
                for start, end in ((0, 1), (1, 2), (2, 17), (17, 64)):
                    for _ in range(start, end):
                        run.step()
                    advance(exact, chart.data, SCHEDULES['pdcfr+'], start, end)
                    for a, b in zip(exact, run.state, strict=True):
                        self.assertEqual(a.tobytes(), b[mapping].tobytes())

    def test_fixed_profile_matches_exact_backup_on_retained_rows(self):
        rng = np.random.default_rng(42)
        for name in ('kuhn', 'kuhn13', 'leduc'):
            game = PokerAdapter(name)
            p = rng.random((len(game.counts), game.width))
            p[np.arange(game.width)[None, :] >= game.counts[:, None]] = 0.
            p /= p.sum(axis=1, keepdims=True)
            depth = problem(game, 'round' if name == 'leduc' else '2')
            full = DepthProblem(game)
            a = RecursiveCFR(depth, Boundary(depth, 'profile', p), p)
            b = RecursiveCFR(full, Boundary(full, 'profile', p), p)
            for seat in (0, 1):
                _, q1 = a.seat_backup(seat, p)
                _, q2 = b.seat_backup(seat, p)
                np.testing.assert_array_equal(q1[depth.active], q2[depth.active])

    def test_public_root_lp_matches_independent_full_game(self):
        for name in ('kuhn', 'kuhn13', 'leduc'):
            game = PokerAdapter(name)
            roots = tuple(game.child(game.root, a, edge)
                          for a, edge in enumerate(game.edges(game.root)))
            leaf = ContinuationLP(game, roots)
            result = leaf.solve(np.ones((len(roots), 2)))
            independent = PinnedOracle(materialized(name)).equilibrium
            self.assertAlmostEqual(result.value, independent.value, places=9)
            np.testing.assert_allclose(result.bounds, independent.value, rtol=0., atol=1e-8)

    def test_zero_range_retains_counterfactual_mass(self):
        game = PokerAdapter('kuhn')
        depth = problem(game, '1')
        p = initial(game.counts, game.width)[0]
        boundary = Boundary(depth, 'equilibrium', p, entry_caps=True)
        for model in boundary.models.values():
            reach = np.ones((len(model.roots), 2))
            reach[:, 0] = model.entry[:, 0] != 0
            x = model.solve(reach, blueprint=p)
            self.assertGreater(x.mass[0][0], 0.)
            self.assertLess(x.bounds[1]-x.bounds[0], 1e-8)
            old = model.solve(reach)
            self.assertAlmostEqual(x.value, old.value)
            reach[:, 1] = 0.
            empty = model.solve(reach)
            self.assertEqual(empty.value, 0.)
            np.testing.assert_array_equal(empty.mass[0], 0.)
            self.assertGreater(empty.mass[1].sum(), 0.)

    def test_neural_fallback_is_lazy_and_charged_at_exact_entry(self):
        game = PokerAdapter('kuhn')
        depth = problem(game, '1')
        p = initial(game.counts, game.width)[0]
        used = Work()
        boundary = Boundary(depth, 'neural', p, neural=lambda model, reach, seat: None)
        self.assertEqual(boundary.setup_visits, 0)
        self.assertEqual(len(boundary.fallback), 0)
        got = boundary.messages(p, 0, used)
        expect = Boundary(depth, 'equilibrium', p).messages(p, 0, Work())
        for key in got:
            np.testing.assert_array_equal(got[key], expect[key])
        self.assertEqual(used.neural_unsupported, len(depth.roots))
        self.assertGreater(used.continuation, 0)
        counted = used.continuation
        boundary.messages(p, 1, used)
        self.assertEqual(used.continuation, counted)
        self.assertEqual(used.cache_hits, len(depth.roots))

    def test_exact_off_support_caps_are_not_unique_limits(self):
        result = small_game()
        self.assertEqual(result['zero_reach_deviation_interval'], [-1., 1.])
        self.assertEqual(result['capped_villain'], [.5, .5])
        self.assertEqual(result['capped_slack'], 0.)
        left, right = result['limits'][-2:]
        self.assertEqual(left['conditional_values'][1:], [-1., 1.])
        self.assertEqual(right['conditional_values'][1:], [1., -1.])

    def test_reuse_keeps_only_rows_with_unmodified_continuations(self):
        game = PokerAdapter('kuhn13')
        p = initial(game.counts, game.width)[0]
        shallow = problem(game, '2')
        deep = problem(game, 'full')
        run = RecursiveCFR(shallow, Boundary(shallow, 'profile', p), p)
        run.step()
        proposal = run.deepen(deep, Boundary(deep, 'profile', p), p, 'compatible')
        self.assertTrue(shallow.compatible.any())
        for old, new in zip(run.state[1:], proposal.state[1:], strict=True):
            np.testing.assert_array_equal(new[shallow.compatible], old[shallow.compatible])
            np.testing.assert_array_equal(new[~shallow.compatible], 0.)
        np.testing.assert_array_equal(proposal.clock > 0, shallow.compatible)

    def test_invalid_cut_splits_private_information(self):
        game = PokerAdapter('kuhn')
        with self.assertRaisesRegex(ValueError, 'splits'):
            DepthProblem(game, cut=lambda ctx, depth: depth == 0 and ctx.state.cards[1] == 0)


if __name__ == '__main__':
    unittest.main()
