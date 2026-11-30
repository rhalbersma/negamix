"""Independent payoff and linearized-perturbation checks. BSL-1.0."""
import unittest
import numpy as np

from neural_only import chance
from neural_kuhn_spectral import PUBLISHED, TUNED, validate
from standard_leduc_spectral import solve, standard
from tabular_leduc import critic, tree_arrays


class SpectralChecks(unittest.TestCase):
    def test_standard_leduc_value_and_critic(self):
        game=standard()
        x,y=solve(game)
        self.assertAlmostEqual(x@(game.matrix@y),-.085606424078,9)
        t=tree_arrays(game)
        p=np.broadcast_to((np.arange(t[0].shape[1])[None,None]<t[1][:,None,None]) /
                          np.maximum(t[1][:,None,None],1), (game.N,3,t[0].shape[1])).copy()
        q=2*critic(p,*t,game.term,np.array([chance(b) for b in game.pub]))
        x,y=game.realization(p)
        self.assertAlmostEqual((p[0]*q[0]).sum(-1).mean(),x@(game.matrix@y),11)
        a,b=solve(game,.0001)
        for plan,groups in zip((a,b),game.groups):
            for parent,starts,_ in groups:
                for s in starts:
                    self.assertTrue(np.all(plan[s:s+3]>=.0001*plan[parent:parent+3]-1e-10))

    def test_forced_nonlinear_kuhn_remainder(self):
        for params in (PUBLISHED,TUNED):
            r=validate(params)['forced_remainder']
            self.assertLess(r[1][1],.02*r[0][1])
            self.assertLess(r[2][1],.03*r[1][1])


if __name__=='__main__':
    unittest.main()
