"""Mathematical checks for neural restart targets. SPDX-License-Identifier: BSL-1.0."""
import math
import unittest

import numpy as np

from neural_only import A, Game
from neural_strategic import CappedCritic, active_prefix, cfr_targets
from tabular_leduc import cfr_step


class TargetsTest(unittest.TestCase):
    def test_capped_cfr_targets_match_existing_update(self):
        game = Game(16)
        critic = CappedCritic(game)
        rng = np.random.default_rng(23)
        legal = np.arange(A)[None,None,:] < np.array([len(x) for x in game.ch])[:,None,None]
        p = rng.uniform(.2,1.,(game.N,3,A))*legal
        p /= p.sum(-1,keepdims=True).clip(1e-15)
        regret = rng.uniform(0.,.02,p.shape)*legal
        pv = critic.vectors(p)
        rv = critic.vectors(regret)
        x,y = critic.plans(pv)
        q = critic.action_values(p,(0,1))
        target,policy = cfr_targets(regret,p,q,legal,False)
        for seat,g in enumerate((game.matrix@y,-(game.matrix.T@x))):
            got = cfr_step(critic.rows[seat],pv[seat],rv[seat],g/2)
            idx = critic.entries[seat][2].ravel()
            np.testing.assert_allclose(rv[seat][idx],critic.vectors(target)[seat][idx],atol=1e-14)
            np.testing.assert_allclose(got[idx],critic.vectors(policy)[seat][idx],atol=1e-13)

    def test_direct_ireg_against_bisection(self):
        rng = np.random.default_rng(3)
        for k in range(2,7):
            for _ in range(60):
                regret = rng.uniform(0.,1.,k)
                q = rng.normal(size=k)
                d = regret+q-np.max(regret+q)
                norm = np.linalg.norm(regret)
                lo,hi = 0.,norm
                for _ in range(60):
                    a = (lo+hi)/2
                    if np.linalg.norm(np.maximum(d+a,0))>norm:
                        hi = a
                    else:
                        lo = a
                actual = active_prefix(regret,q)
                np.testing.assert_allclose(actual,d+(lo+hi)/2,atol=1e-13)
                np.testing.assert_allclose(actual,active_prefix(regret,q+4),atol=1e-13)

    def test_ireg_ties_and_extreme_norms(self):
        for scale in (1e-150,1.,1e150):
            r = np.array([1.,2.,0.])*scale
            q = np.array([1.,0.,-5.])*scale
            output = active_prefix(r,q)
            self.assertAlmostEqual(math.hypot(*np.maximum(output/scale,0)),math.sqrt(5))
            self.assertEqual(output[0],output[1])
            self.assertLess(output[2],0.)
        np.testing.assert_array_equal(active_prefix(np.zeros(3),np.array([1.,1.,-2.])),[0.,0.,-3.])

    def test_optimism_preserves_accumulator(self):
        r = np.array([[[.4,.2]]])
        p = np.array([[[2/3,1/3]]])
        q = np.array([[[.2,0.]]])
        legal = np.ones_like(q,dtype=bool)
        a,b = cfr_targets(r,p,q,legal,False)
        c,d = cfr_targets(r,p,q,legal,True)
        np.testing.assert_array_equal(a,c)
        self.assertGreater(float(d[0,0,0]),float(b[0,0,0]))


if __name__=='__main__':
    unittest.main()
