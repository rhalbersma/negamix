"""Checks for sequence-form dual MMD. SPDX-License-Identifier: BSL-1.0."""
import unittest

import numpy as np

from sequence_mmd_milestone import SequenceGame, dual_mmd
from strategic_acceleration import GameChart


class SequenceMMDMilestoneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = SequenceGame(GameChart('leduc'))

    def test_conjugate_and_gauge(self):
        seq = self.seq
        rng = np.random.default_rng(7)
        p = seq.chart.neutral*rng.uniform(.1,1.,seq.chart.neutral.shape)
        p /= p.sum(axis=1,keepdims=True)
        dual = seq.encode(p)
        normal = np.concatenate([E.T@rng.normal(size=E.shape[0]) for E in seq.chart.game.E])
        for actual, expected in zip(seq.decode(dual+normal)[1],seq.chart.realization(p)):
            np.testing.assert_allclose(actual,expected,atol=1e-14)

    def test_fixed_step_matches_entropy_gradient_formulation(self):
        seq = self.seq
        u = seq.encode(seq.chart.neutral)
        g = seq.gradient(seq.decode(u)[1])
        # Direct derivative of the perspective has log(p)+1 on every
        # action sequence, minus one on its parent for each child row.
        gradient = u.copy()
        for rows,part in zip(seq.rows,seq.parts(gradient)):
            for row in rows:
                part[row[0]:row[0]+3] -= 1
                for start in row[1:]:
                    if start < 0:
                        break
                    part[start:start+3] += 1
        eta,alpha = .21,.1
        direct = (gradient+eta*g)/(1+eta*alpha)
        updated,_ = dual_mmd(u,seq.zeros,g,eta,alpha,0.)
        for actual,expected in zip(seq.decode(updated)[1],seq.decode(direct)[1]):
            np.testing.assert_allclose(actual,expected,atol=1e-14)

    def test_restricted_prox_preserves_fixed_mass_and_derivative(self):
        seq = self.seq
        fixed = seq.support_face()
        ref = seq.encode(seq.chart.face)
        p,x = seq.decode(ref,fixed)
        S,W,lift = seq.geometry(p,x,fixed)
        direction = np.random.default_rng(17).normal(size=len(S))
        direction /= np.linalg.norm(direction)
        def gradient(t):
            pi,plans = seq.decode(ref+t*lift@direction,fixed)
            for f,conditional in zip(fixed,pi):
                np.testing.assert_array_equal(conditional[f>=0],f[f>=0])
            return W.T@seq.gradient(plans)
        np.testing.assert_allclose((gradient(1e-5)-gradient(-1e-5))/2e-5,
                                   S@direction,atol=1e-10)


if __name__ == '__main__':
    unittest.main()
