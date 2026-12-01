"""Price propagation, interacting returns and alpha-beta regression. BSL-1.0."""

import unittest
import numpy as np

from decision_economics import Request, economic_choice, negamax, aspiration, ridge


class EconomicsTest(unittest.TestCase):
    def test_linear_price_transfer(self):
        root=Request(.5,.4,.01)
        local=root.child(.25,other=.1)
        self.assertAlmostEqual(local.threshold,1.6)
        self.assertAlmostEqual(local.price,1.6)
        self.assertAlmostEqual(local.tolerance,.04)
        self.assertAlmostEqual(.25*local.surplus(.7,.5),root.surplus(.25*.7,.5))

    def test_joint_offer_and_deadline(self):
        request=Request(0.,1.)
        offers=[('a',0.,.04),('b',0.,.04),('pair',.2,.08)]
        self.assertEqual(economic_choice(offers,request,deadline=.1),'pair')
        self.assertIsNone(economic_choice(offers,request,deadline=.06))

    def test_negamax_windows(self):
        tree=((3.,4.),(1.,20.))
        for reverse in (False,True):
            self.assertEqual(negamax(tree,reverse=reverse)[0],3.)
            score,work,redo=aspiration(tree,0.,.5,reverse=reverse)
            self.assertEqual(score,3.)
            self.assertTrue(redo)
            self.assertGreater(work,negamax(tree,reverse=reverse)[1])

    def test_ridge_predicts_new_inputs(self):
        x=np.arange(10.).reshape(-1,1)
        y=2*x+1.
        np.testing.assert_allclose(ridge(x,y,1e-9)([[10.],[11.]]),[[21.],[23.]],atol=1e-8)


if __name__=='__main__':
    unittest.main()
