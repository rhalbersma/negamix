"""Exact controls for local context reuse. SPDX-License-Identifier: BSL-1.0."""

import unittest
import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import best_responses
from negamix_implicit import ImplicitGame
from negamix_throughput import LocalGame, LocalSearch, ObservedTable
from negamix_transposition import BoundedSearch
from test_negamix_implicit import random_policy


class LocalityTest(unittest.TestCase):
    def test_exact_profiles_and_contexts(self):
        for name in GAMES_ORDER:
            old, new = ImplicitGame(name), LocalGame(name)
            explicit = load_game(name)
            p = random_policy(explicit, 42)
            for i in (-1, *range(len(old.paths))):
                forest = new.forest(i)
                reference = old.forest(i)
                self.assertEqual(forest.roots, reference.roots)
                np.testing.assert_array_equal(forest.infos, reference.infos)
                for child in new.successors(forest):
                    self.assertEqual(child.roots, old.forest(child.observation).roots)
            for incremental in (False, True):
                a = BoundedSearch(old, p, capacity=262144, incremental=incremental)
                b = LocalSearch(new, p, capacity=262144, incremental=incremental)
                for depth, budget in ((1, 1), (2, 4), (2, 4)):
                    np.testing.assert_array_equal(a.run(depth, budget), b.run(depth, budget))
                    for x, y in zip([r for r in a.log if 'hero' in r],
                                    [r for r in b.log if 'hero' in r], strict=True):
                        self.assertEqual(x['caps'], y['caps'])
                        self.assertEqual(x['certified'], y['certified'])

    def test_miss_categories(self):
        table = ObservedTable(1000, 'fifo')
        a, b = ('layout', (1, 2)), ('layout', (1, 3))
        self.assertIsNone(table.get(a))
        self.assertIsNone(table.get(b))
        table.put(a, b'a')
        table.clear()
        self.assertIsNone(table.get(a))
        self.assertEqual(table.categories['layout', 'compulsory'], 1)
        self.assertEqual(table.categories['layout', 'key_mismatch'], 1)
        self.assertEqual(table.categories['layout', 'explicit_clear'], 1)

    def test_projected_candidate_uses_the_same_certificate(self):
        g, x = load_game('leduc'), LocalGame('leduc')
        p = random_policy(g, 42)
        original = best_responses(p, g.data)
        search = LocalSearch(x, p, directions=True, projected_first=0.)
        for _ in range(2):
            new = search.run(2, 4)
            self.assertTrue(np.all(best_responses(new, g.data)
                                   <= original + search.ledger + 2e-13))


if __name__ == '__main__':
    unittest.main()

