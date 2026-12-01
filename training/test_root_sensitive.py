"""Budgeted dual-plane completion safety. BSL-1.0."""

import unittest
import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import best_responses, policy
from pinned_root_oracle import PinnedOracle
from probe_root_sensitive import Bundle


class BundleTest(unittest.TestCase):
    def test_complete_offer_preserves_two_seat_caps(self):
        for name in ('perturbed','kuhn'):
            g=load_game(name)
            p=policy(np.random.default_rng(42).random((len(g.counts),g.data[-1])),g.counts)
            o=PinnedOracle(g)
            b=Bundle(o,p)
            prior=best_responses(p,g.data)
            previous=o.loss(b.strategy)[0]
            for _ in range(8):
                b.step()
                b.offer_rival(p)
                score=o.loss(b.strategy)[0]
                self.assertLessEqual(score,previous+1e-9)
                self.assertTrue(np.all(best_responses(b.strategy,g.data)<=prior+2e-12))
                previous=score
            self.assertLessEqual(len(b.planes),8)
            self.assertGreater(b.pins,1)


if __name__=='__main__':
    unittest.main()
