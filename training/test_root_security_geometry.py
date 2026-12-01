"""Regression checks for root polyhedral geometry. BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import policy
from pinned_root_oracle import PinnedOracle
from root_security_geometry import RootGeometry, components
from run_generic_negamix import assumptions


class GeometryTest(unittest.TestCase):
    def test_support_concavity_and_fixed_pin(self):
        for name in GAMES_ORDER:
            g=load_game(name)
            o=PinnedOracle(g)
            chart=RootGeometry(o)
            rng=np.random.default_rng(42)
            for _ in range(3):
                a,b=(policy(rng.random((len(g.counts),g.data[-1])),g.counts) for _ in range(2))
                left,right=chart.at(a),chart.at(b)
                self.assertAlmostEqual(left.value,o.solve(a).value,places=9)
                self.assertLessEqual(right.value,left.upper(b-a)+2e-9)
                self.assertGreaterEqual(chart.at(.5*(a+b)).value,
                                        .5*(left.value+right.value)-2e-9)

    def test_kuhn_flat_face(self):
        g=load_game('kuhn')
        o=PinnedOracle(g)
        p,q=[v for _,v in assumptions(g,'kuhn')][::2]
        self.assertGreater(np.linalg.norm(p[o.rows]-q[o.rows]),.1)
        for t in (0.,.1,.4,.7,1.):
            self.assertLess(o.loss(t*p+(1-t)*q)[0],2e-9)

    def test_bound_decomposes(self):
        r=components(.4,.1,.05,-.2)
        self.assertAlmostEqual(r['bound'],r['game_value']+r['root_loss']+r['continuation'])


if __name__=='__main__':
    unittest.main()
