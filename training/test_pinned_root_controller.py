"""Controller closure, safety and persistence regressions. SPDX-License-Identifier: BSL-1.0."""

import unittest
import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses, policy
from negamix_throughput import LocalGame
from pinned_root_controller import Controller, RootSearch
from pinned_root_oracle import PinnedOracle
from run_generic_negamix import assumptions


class ControllerTest(unittest.TestCase):
    def test_public_branch_cut(self):
        game = LocalGame('leduc')
        forest = game.forest(-1)
        ordinary = game.layout(forest, 2)
        same = game.layout(forest, (2, 2))
        np.testing.assert_array_equal(ordinary.kinds, same.kinds)
        np.testing.assert_array_equal(ordinary.live, same.live)
        selective = game.layout(forest, (2, 1))
        self.assertLess(len(selective.kinds), len(ordinary.kinds))
        matrix = LocalGame('pennies')
        with self.assertRaisesRegex(ValueError, 'split'):
            matrix.layout(matrix.forest(-1), (2, 1))

    def test_bounds_and_cache_eviction(self):
        for name in GAMES_ORDER:
            game, graph = load_game(name), LocalGame(name)
            p = policy(np.random.default_rng(42).random((len(game.counts), game.data[-1])),
                       game.counts)
            oracle = PinnedOracle(game)
            start = best_responses(p, game.data)
            runs = [Controller(RootSearch(graph, p, capacity=n)) for n in (0, 65536)]
            previous = [c.bound for c in runs]
            for i, effort in enumerate((1, 1, 2, 4, 8, 16)):
                for j, c in enumerate(runs):
                    if i % 2:
                        c.search.discard_computation()
                    state = c.step(effort)
                    self.assertLessEqual(state['bound'], previous[j]+2e-13)
                    previous[j] = state['bound']
                    self.assertLessEqual(oracle.loss(c.witness)[0], c.bound+2e-10)
                    self.assertTrue(np.all(best_responses(c.witness, game.data)
                                           <= start+c.search.ledger+2e-13))
                np.testing.assert_array_equal(runs[0].witness, runs[1].witness)
            self.assertEqual(runs[0].full_effort, 18)
            self.assertEqual(runs[0].search.raw[-1, None].step, 18)

    def test_stop_with_feasible_witness(self):
        game = load_game('leduc')
        p = next(p for _, p in assumptions(game, 'leduc'))
        s = RootSearch(LocalGame('leduc'), p, capacity=0)
        c = Controller(s, stop=1e-6)
        answer = c.step(1)
        self.assertEqual(answer['action'], 'stop')
        self.assertIsNone(c.proxy)
        self.assertEqual(s.work.map_edges, 0)
        np.testing.assert_array_equal(c.witness, p)


if __name__ == '__main__':
    unittest.main()

