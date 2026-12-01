"""Differential and game-rule tests for the scaling variants. BSL-1.0."""

import unittest
import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses, policy
from negamix_scaling_games import CASES, RankLeduc, Targets, explicit_reference
from negamix_throughput import LocalGame, LocalSearch


class ScalingTest(unittest.TestCase):
    def test_leduc_standard_rank_isomorphism(self):
        old = load_game('leduc')
        new = explicit_reference(RankLeduc())
        np.testing.assert_array_equal(new.groups, old.groups)
        np.testing.assert_array_equal(new.data[7], old.data[7])
        p = policy(np.random.default_rng(42).random((len(old.counts), old.data[-1])), old.counts)
        np.testing.assert_allclose(best_responses(p, old.data), best_responses(p, new.data),
                                   atol=2e-14, rtol=0.)

    def test_same_board_and_different_strategic_keys(self):
        g = Targets(5, 4, 2, memoize=True)
        a = b = next(iter(g.edges(next(iter(g.edges(g.root)))[1])))[1]
        for x, y in zip((0, 1, 2), (2, 1, 0), strict=True):
            a = next(s for _, s in g.edges(a) if s.public[-1] == x)
            b = next(s for _, s in g.edges(b) if s.public[-1] == y)
        self.assertEqual(a.data, b.data)
        self.assertNotEqual(a.public, b.public)
        g.templates.cache_clear()
        aa, bb = tuple(g.edges(a)), tuple(g.edges(b))
        self.assertEqual(g.templates.cache_info().hits, 1)
        self.assertEqual([s.payoff for _, s in aa], [s.payoff for _, s in bb])
        self.assertNotEqual([s.public for _, s in aa], [s.public for _, s in bb])

    def test_dice_and_hidden_board_differential(self):
        for name in ('dice-f3-b6', 'board-s5-d4-h3'):
            factory = CASES[name]
            game, ref = LocalGame(factory()), explicit_reference(factory())
            p = policy(np.random.default_rng(43).random((len(ref.counts), ref.data[-1])),
                       ref.counts)
            s = LocalSearch(game, p, capacity=32768, incremental=True)
            result = s.run(2, 4)
            expected = best_responses(result, ref.data)
            self.assertTrue(np.all(expected <= best_responses(p, ref.data)+s.ledger+2e-13))
            np.testing.assert_allclose(game.best_responses(result), expected, atol=2e-14, rtol=0.)

    def test_perfect_information_uses_negamax(self):
        game = LocalGame(Targets(5, 4, 0))
        p = policy(np.zeros((len(game.counts), game.width)), game.counts)
        s = LocalSearch(game, p, capacity=0)
        self.assertTrue(s.perfect)
        policy_out, stats = s.generator(game.forest(-1), None, 1)
        self.assertEqual(stats['updates'], 0)
        self.assertEqual(stats['prefix_passes'], 1)
        np.testing.assert_array_equal(game.best_responses(policy_out).sum(), 0.)


if __name__ == '__main__':
    unittest.main()

