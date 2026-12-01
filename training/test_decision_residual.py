"""Exact directional accounting and damped correction tests. BSL-1.0."""

import unittest
import numpy as np

from decision_residual import Residual
from generic_leduc_games import load_game
from root_observability import jacobian


class ResidualTest(unittest.TestCase):
    def test_matrix_free_and_schur_match_dense(self):
        game=load_game('perturbed')
        p=np.array([[.2,.3,.5],[.21,.46,.33]])
        r=Residual(game,p,[0])
        k=jacobian(r.face.forces,r.z)
        direction=np.arange(1.,len(r.z)+1.)
        np.testing.assert_allclose(r.tangent(direction),k@direction,atol=2e-10)
        mu=.03
        ref=np.linalg.solve(k-mu*np.eye(len(k)),-r.g)
        got,_=r.krylov(8,mu)
        np.testing.assert_allclose(got,ref,atol=2e-7)
        schur,info=r.schur(8,mu)
        np.testing.assert_allclose(schur,ref,atol=2e-7)
        self.assertFalse(any(info['descendant_status']))
        self.assertGreater(r.work.force_evaluations,10)


if __name__=='__main__':
    unittest.main()
