# SPDX-License-Identifier: BSL-1.0
"""S9b tests: procedural CFR+/PDCFR+ (s9_procedural) and safe re-solving (s9_resolve)."""

import unittest

import numpy as np

from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import initial
from generic_neural_tree import best_responses, policy
from s9_procedural import (CHANCE, TERMINAL, Index, RulesGame, Solver, best_response, expected_value, nashconv,
                           native_exploit, tree_rows)

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13')
VALUES = {'pennies': 0., 'rps': 0., 'perturbed': .5, 'kuhn': -1 / 18, 'kuhn13': -5 / 78}


class ProceduralTests(unittest.TestCase):
    def test_per_iterate_parity_with_repository_optimizer(self):
        """Depth-first, compiled and the repository's materialized `advance` agree bitwise per iterate."""
        for name in GAMES:
            game = RulesGame(name)
            ix = Index(game)
            tree, perm = tree_rows(name, ix)
            for method in ('cfr+', 'pdcfr+'):
                ref = initial(tree.counts, tree.data[-1])
                df = Solver(game, ix, method, engine='depth-first')
                cp = Solver(game, ix, method, engine='compiled')
                for t in range(1, 17):
                    advance(ref, tree.data, SCHEDULES[method], t - 1, t)
                    df.run(1)
                    cp.run(1)
                    for x, y, z in zip(df.state, cp.state, ref):
                        np.testing.assert_array_equal(x, y)
                        np.testing.assert_array_equal(x[perm], z)
                self.assertEqual(df.work.history_visits, cp.work.history_visits)
                self.assertEqual(df.work.history_visits, 2 * 16 * ix.histories)

    def test_full_depth_equilibria(self):
        for name in GAMES:
            game = RulesGame(name)
            ix = Index(game)
            s = Solver(game, ix, 'pdcfr+')
            nc = s.solve(tol=1e-10, max_iterations=4096)
            self.assertLessEqual(nc, 1e-10, name)
            self.assertAlmostEqual(expected_value(game, ix, s.average()), VALUES[name], delta=1e-9)
            c = Solver(game, ix, 'cfr+').run(2048)
            self.assertLess(c.nashconv()[0], 1e-3, name)
            if name == 'perturbed':
                np.testing.assert_allclose(s.average()[ix.rows[(0, (), None)]], [1 / 7, 3 / 7, 3 / 7], atol=1e-6)

    def test_exploitability_evaluators_agree(self):
        """Our depth-first best response, the repository's array best response and native `exploit`."""
        rng = np.random.default_rng(7)
        for name in GAMES:
            game = RulesGame(name)
            ix = Index(game)
            tree, perm = tree_rows(name, ix)
            for _ in range(3):
                p = policy(rng.random((ix.n, ix.width)), ix.counts)
                nc, seats = nashconv(game, ix, p)
                ref = best_responses(np.ascontiguousarray(p[perm]), tree.data)
                np.testing.assert_allclose(seats, ref, atol=1e-12)
                if name.startswith('kuhn'):
                    self.assertAlmostEqual(native_exploit(name, ix, p), nc / 2, delta=1e-12)
        ix = Index(RulesGame('kuhn'))
        self.assertAlmostEqual(native_exploit('kuhn', ix, ix.uniform()), 0.458333333333333, delta=1e-12)
        ix = Index(RulesGame('kuhn13'))
        self.assertAlmostEqual(native_exploit('kuhn13', ix, ix.uniform()), 0.413461538461538, delta=1e-12)

    def test_frozen_information_sets(self):
        """Freeze all of player 0 in KP3: player 1's average becomes a best response; frozen rows never move."""
        game = RulesGame('kuhn')
        ix = Index(game)
        rng = np.random.default_rng(3)
        fixed = policy(rng.random((ix.n, ix.width)), ix.counts)
        frozen = {i: fixed[i] for i in range(ix.n) if ix.seats[i] == 0}
        for engine in ('depth-first', 'compiled'):
            s = Solver(game, ix, 'pdcfr+', frozen=frozen, engine=engine)
            s.run(256)
            for i, v in frozen.items():
                np.testing.assert_array_equal(s.current()[i], v)
                np.testing.assert_array_equal(s.average()[i], v)
                np.testing.assert_array_equal(s.state[0][i], v)
            nc, (v0, v1) = s.nashconv()
            self.assertLess(nc, 1e-9)
            br1 = best_response(game, ix, s.average(), 1)['value']
            self.assertAlmostEqual(br1, -expected_value(game, ix, s.average()), delta=1e-9)

    def test_perfect_recall_is_checked(self):
        class Forgetful:
            """Player 0 moves twice but forgets its first move at the second."""
            def expand(self, s):
                if len(s) == 2:
                    return TERMINAL, float(s[0] == s[1])
                return 0, (('x', len(s) == 1) if len(s) else ('root',), [s + (0,), s + (1,)])
            def root(self):
                return ()
        with self.assertRaises(ValueError):
            Index(Forgetful())


if __name__ == '__main__':
    unittest.main()
