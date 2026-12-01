"""Independent subset enumeration, affine, and infeasible-set regressions. BSL-1.0."""

import itertools
import unittest

import numpy as np

from belief_bootstrap_game import Benchmark
from generic_neural_tree import policy
from repair_frontier import RepairOracle
from run_repair_bounds import certificates


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.game=Benchmark('kuhn')
        legal=self.game.legal[self.game.row_obs]
        self.anchor=policy(legal.astype(float),self.game.game.counts)

    def test_integer_budget_agrees_with_exhaustive_kuhn(self):
        o=RepairOracle(self.game,self.anchor,0)
        expected=min(o.fixed(rows).loss for rows in itertools.combinations(o.own,2))
        actual,bound=o.mixed_integer(2,20.)
        self.assertEqual(bound['status'],0)
        self.assertLessEqual(len(actual.rows),2)
        self.assertAlmostEqual(expected,actual.loss,places=8)
        self.assertAlmostEqual(actual.loss*1e6,bound['bound'],places=4)
        locked=np.setdiff1d(o.own,actual.rows)
        np.testing.assert_array_equal(actual.behavior[locked],self.anchor[locked])

    def test_mip_minimum_count(self):
        o=RepairOracle(self.game,self.anchor,1)
        expected=None
        threshold=1e-4
        for k in range(len(o.own)+1):
            if any(o.fixed(rows).loss<=threshold for rows in itertools.combinations(o.own,k)):
                expected=k
                break
        actual,bound=o.mixed_integer(len(o.own),20.,target=threshold)
        self.assertEqual(bound['status'],0)
        self.assertAlmostEqual(bound['bound'],expected,places=6)
        self.assertLessEqual(actual.loss,threshold+1e-9)

    def test_affine_includes_equilibrium_endpoint(self):
        for seat in (0,1):
            o=RepairOracle(self.game,self.anchor,seat)
            target=self.game.exact_policy()
            direction=np.asarray([o.plan(target)-o.base])
            r=o.affine(direction)
            self.assertLess(r.loss,1e-9)
            np.testing.assert_array_equal(r.behavior[self.game.game.seats!=seat],
                                           self.anchor[self.game.game.seats!=seat])

    def test_conflicts_disjoint_and_valid(self):
        o=RepairOracle(self.game,self.anchor,0)
        lower=certificates(o,1e-6)
        self.assertGreater(len(lower),0)
        all_rows=[i for v in lower for i in v['pins']]
        self.assertEqual(len(all_rows),len(set(all_rows)))
        self.assertTrue(all(v['loss_lower']>1e-6 for v in lower))


if __name__=='__main__':
    unittest.main()
