# SPDX-License-Identifier: BSL-1.0
"""Standard Leduc rank expansion, physical chance and fixed LP3 fingerprints."""
import hashlib
from itertools import permutations
import unittest

import numpy as np

from belief_bootstrap_game import Benchmark
from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import initial, procedural
from neural_only import chance


def digest(arrays):
    value = hashlib.sha256()
    for array in arrays:
        value.update(str(array.shape).encode()+str(array.dtype).encode()+array.tobytes())
    return value.hexdigest()


class LeducRanks(unittest.TestCase):
    def test_lp3_alias_and_archived_float64_fingerprints(self):
        def arrays(game):
            return (*game.tree[:-1], game.game.groups, game.game.observations,
                    game.chance, game.parent, game.tokens)

        g = Benchmark('lp3')
        self.assertEqual(digest(arrays(g)), digest(arrays(Benchmark('leduc'))))
        self.assertEqual(digest(arrays(g)), '7f3eb38c8a8c47f77936af3bdc02f8b60b90496af06188a5e97639fe4575dcc5')
        checks = {'cfr+': 'fa878f19e170c3a8e0b89f31aa422388675ba42f9f678e600cf03adeed783a09',
                  'pdcfr+': 'a48c74b40dc60f66cccdf3f6985a6f3dcd72f165de4534586319cbc097314af3'}
        for method, expected in checks.items():
            state = initial(g.game.counts, g.width)
            advance(state, g.tree, SCHEDULES[method], 0, 128)
            self.assertEqual(digest(state), expected)

    def test_lp13_exact_physical_deal_counts(self):
        counts = np.zeros((13,13,13), dtype=int)
        for x,y,z in permutations(range(26),3):
            counts[x//2,y//2,z//2] += 1
        for board in range(13):
            np.testing.assert_allclose(chance(board,13), counts[:,:,board]/15600, rtol=2e-16, atol=1e-18)
        np.testing.assert_allclose(chance(-1,13), counts.sum(axis=2)/15600, rtol=2e-16, atol=1e-18)

    def test_lp13_private_deal_path_roundtrip(self):
        g = procedural('lp13')
        roots = tuple(g.children(g.root))
        self.assertEqual(len(roots),169)
        for start in (roots[0], roots[-1]):
            frontier = [start]
            while frontier:
                node = frontier.pop()
                self.assertEqual(g.decode(node.path), node)
                frontier.extend(g.children(node))


if __name__ == '__main__':
    unittest.main()
