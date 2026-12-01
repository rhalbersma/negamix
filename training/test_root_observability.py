"""Differential checks for active faces and descendant elimination. BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import policy
from pinned_root_oracle import PinnedOracle
from root_observability import Face, Product, jacobian, schur_study
from spectral_control import coupled


class ObservabilityTest(unittest.TestCase):
    def test_complete_transition(self):
        g=load_game('rps')
        p=np.full((2,3),1/3)
        f=Face(g,p,[0])
        x=np.r_[f.z,f.z]
        pars=(.1,1.,.05)
        np.testing.assert_allclose(coupled(jacobian(f.forces,f.z),*pars),
                                   jacobian(lambda x:f.transition(x,pars),x),atol=2e-10)

    def test_schur_cancel_and_singular(self):
        k=np.array([[1.,.1],[.1,.01]])
        solved=schur_study(k,[0])
        self.assertTrue(solved['ordinary_defined'])
        self.assertAlmostEqual(solved['norm'],0.)
        unsolved=schur_study(np.array([[0.,1.],[-1.,0.]]),[0])
        self.assertFalse(unsolved['ordinary_defined'])
        self.assertAlmostEqual(unsolved['incompatibility'],1.)
        self.assertAlmostEqual(unsolved['null_root_coupling'],1.)

    def test_hidden_and_depth_controls(self):
        for depth,types in ((0,1),(3,1),(3,3)):
            g=Product(delay=depth,types=types).game()
            p=policy(np.ones((len(g.counts),g.data[-1])),g.counts)
            o=PinnedOracle(g,observation=0,seat=0)
            self.assertAlmostEqual(o.loss(p)[0],0.)
            f=Face(g,p,o.rows)
            self.assertLess(np.linalg.norm(f.forces(f.z)),1e-10)


if __name__=='__main__':
    unittest.main()
