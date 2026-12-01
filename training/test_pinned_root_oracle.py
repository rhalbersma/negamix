"""Independent pinned sequence LP tests. SPDX-License-Identifier: BSL-1.0."""

import unittest
import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses, policy
from pinned_root_oracle import PinnedOracle
from run_generic_negamix import assumptions


class OracleTest(unittest.TestCase):
    def test_pennies_analytic(self):
        game = load_game('pennies')
        for seat in (0, 1):
            o = PinnedOracle(game, observation=seat, seat=seat)
            self.assertAlmostEqual(o.equilibrium.value, 0.)
            for p in (0., .125, .5, .314159, .9, 1.):
                x = np.full((2, 2), .5)
                x[seat] = p, 1-p
                loss, answer = o.loss(x, verify=True)
                self.assertAlmostEqual(loss, abs(2*p-1), places=11)
                self.assertAlmostEqual(answer.lower, answer.upper, places=11)

    def test_free_continuation_recovered(self):
        for name in ('kuhn', 'leduc'):
            game = load_game(name)
            o = PinnedOracle(game)
            rng = np.random.default_rng(42)
            p = policy(rng.random((len(game.counts), game.data[-1])), game.counts)
            # Modifying both players' descendant rows must not move this LP.
            q = policy(rng.random(p.shape), game.counts)
            q[o.rows] = p[o.rows]
            a, solution = o.loss(p, verify=True)
            b, _ = o.loss(q, verify=True)
            self.assertEqual(a, b)
            completion = o.behavior(solution.realization, p)
            np.testing.assert_allclose(completion[o.rows], p[o.rows], atol=2e-10)
            self.assertAlmostEqual(-best_responses(completion, game.data)[1],
                                   solution.value, places=9)
            self.assertGreaterEqual(
                solution.value, -best_responses(p, game.data)[1]-2e-10)

    def test_frozen_exact_nash_and_orientation(self):
        for name in GAMES_ORDER:
            game = load_game(name)
            o = PinnedOracle(game)
            foe_row = int(np.flatnonzero(game.seats == 1)[0])
            r = PinnedOracle(game, observation=int(game.groups[foe_row,0]), seat=1)
            self.assertAlmostEqual(o.equilibrium.value, -r.equilibrium.value, places=10)
            if name=='kuhn':
                self.assertAlmostEqual(o.equilibrium.value, -1/18, places=10)
            for tag, p in assumptions(game, name):
                self.assertLess(o.loss(p, verify=True)[0], 5e-9, tag)

    def test_subthreshold_mass(self):
        game = load_game('kuhn')
        o = PinnedOracle(game)
        p = policy(np.ones((len(game.counts), game.data[-1])), game.counts)
        p[o.rows] = [1-4e-10, 4e-10]
        loss, solution = o.loss(p, verify=True)
        self.assertGreaterEqual(loss, 0.)
        np.testing.assert_allclose(o.behavior(solution.realization, p)[o.rows], p[o.rows],
                                   atol=1e-9)


if __name__ == '__main__':
    unittest.main()

