"""Eviction, invalidation and certified-fallback checks. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import best_responses, policy
from negamix_implicit import ImplicitGame
from negamix_transposition import BoundedSearch, StrategicTable
from test_negamix_implicit import Signaling, random_policy
from test_generic_negamix import signaling


class TranspositionTests(unittest.TestCase):
    def assert_close(self, a, b):
        np.testing.assert_allclose(a, b, atol=2e-14, rtol=0.)

    def test_fifo_lru_and_zero_capacity(self):
        for replacement, survivor in (('lru', 'a'), ('fifo', 'b')):
            table = StrategicTable(0, replacement)
            slot = table.slot('row')
            slot['a'] = b'data'
            self.assertIsNone(slot.get('a'))
            self.assertEqual(table.used, 0)
            table.capacity = 1024
            slot['a'] = b'data'
            # Allow exactly two like-sized entries, using the measured charge.
            table.capacity = 2 * table.used
            slot['b'] = b'data'
            self.assertEqual(slot.get('a'), b'data')
            slot['c'] = b'data'
            self.assertEqual(table.stats['evictions'], 1)
            self.assertEqual(slot.get(survivor), b'data')
            slot['oversize'] = b'x' * 4096
            self.assertEqual(table.stats['oversize'], 1)
            self.assertLessEqual(table.high_water, table.capacity)

    def test_capacity_is_policy_neutral(self):
        for name in GAMES_ORDER:
            g, implicit = load_game(name), ImplicitGame(name)
            blueprint = random_policy(g, 42)
            br = best_responses(blueprint, g.data)
            for algo in ('cfr+', 'dcfr'):
                config = dict(optimizer=algo, incremental=True, scouting=True)
                a = BoundedSearch(implicit, blueprint, capacity=0, **config)
                b = BoundedSearch(implicit, blueprint, capacity=65536, **config)
                for depth, budget in ((1, 1), (2, 4), (2, 4)):
                    target = a.run(depth, budget, selective=True)
                    old = b.incumbent.copy()
                    states = {k: v.step for k, v in b.raw.items()}
                    if depth == 2 and b.table.stats['evictions'] % 2:
                        b.discard_computation()
                    np.testing.assert_array_equal(b.incumbent, old)
                    self.assertEqual({k: v.step for k, v in b.raw.items()}, states)
                    self.assert_close(b.run(depth, budget, selective=True), target)
                    self.assert_close(b.ledger, a.ledger)
                    self.assertLessEqual(b.table.used, b.table.capacity)
                    self.assertTrue(np.all(best_responses(b.incumbent, g.data)
                                           <= br + b.ledger + 2e-13))

    def test_reach_revaluation_and_changed_fixed_suffix(self):
        game = ImplicitGame(Signaling())
        explicit = signaling()
        neutral = policy(np.ones((len(game.counts), game.width)), game.counts)
        s = BoundedSearch(game, neutral, capacity=262144, incremental=True)
        forest = s.forest_lookup(1)
        first = s.inherit(forest, 1, 0)
        s.incumbent[game.groups[:, 0] == 0] = [1., 0.]
        after = s.inherit(forest, 1, 0)
        self.assertTrue(after[2])
        self.assertIs(first[1], after[1])
        self.assertFalse(np.array_equal(first[0].reach, after[0].reach))
        self.assertFalse(np.array_equal(first[0].caps, after[0].caps))
        s.discard_computation()
        recomputed = s.inherit(s.forest_lookup(1), 1, 0)
        self.assertFalse(recomputed[2])
        self.assert_close(recomputed[0].reach, after[0].reach)
        self.assert_close(recomputed[0].caps, after[0].caps)
        self.assert_close(game.best_responses(s.incumbent),
                          best_responses(s.incumbent, explicit.data))

        g, x = load_game('leduc'), ImplicitGame('leduc')
        p = random_policy(g, 42)
        s = BoundedSearch(x, p, capacity=262144, incremental=True)
        forest = s.forest_lookup(0)
        stale = s.model(forest, 1, 0)[0]
        self.assertTrue(s.model(forest, 1, 0)[1])
        s.incumbent[stale.fixed_infos] = random_policy(g, 43)[stale.fixed_infos]
        current, hit, invalid, _ = s.model(forest, 1, 0)
        self.assertTrue(invalid)
        self.assertFalse(hit)
        self.assertNotEqual(stale.version, current.version)
        expected = x.model(forest, x.layout(forest, 1).live, s.incumbent, 0)
        self.assert_close(expected.payoff.toarray(), current.payoff.toarray())
        self.assertGreater(s.table.stats['invalidations'], 0)

    def test_evicted_research_preserves_fallback(self):
        game = ImplicitGame('pennies')
        blueprint = np.full((2, 2), .5)
        s = BoundedSearch(game, blueprint, capacity=0, trace_limit=3)
        forest = s.forest_lookup(-1)
        boundary, *_ = s.inherit(forest, 1, 0)
        s.discard_computation()
        rejected = blueprint.copy()
        rejected[0] = [1., 0.]
        s.replace(forest, 1, 0, rejected, inherited=boundary)
        self.assert_close(s.incumbent, blueprint)
        s.run(2, 4)
        self.assertLessEqual(len(s.log), 3)
        self.assertEqual(s.table.used, 0)
        self.assertTrue(s.raw)


if __name__ == '__main__':
    unittest.main()

