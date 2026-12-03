# SPDX-License-Identifier: BSL-1.0
"""Numeric checks independent of the experiment runner."""
import unittest

import torch

from negamix_nnue import playing_loss
from nnue_sog_loss import FORMULATIONS, terms


class ObjectiveTest(unittest.TestCase):
    def setUp(self):
        def tensor(values):
            return torch.tensor(values, dtype=torch.float64)

        self.logits = tensor([[[[.25, -.25], [-.5, .5]]], [[[0., 0.], [.5, -.5]]]]).requires_grad_()
        self.prediction = tensor([[[.5, -.4]], [[1.8, .2]]]).requires_grad_()
        joint = tensor([[[.25, .75]], [[.4, .6]]])
        self.out = dict(joint=joint, factors=None, policy=self.logits.softmax(-1), values=self.prediction)
        self.target = dict(joint=joint.flip(-1), belief_factors=None, belief_weight=tensor([1., 1.]),
                           policy=tensor([[[[1., 0.], [0., 1.]]], [[[.25, .75], [0., 0.]]]]),
                           policy_weight=tensor([[[1., 1.]], [[1., 0.]]]),
                           values=tensor([[[0., 0.]], [[0., 0.]]]),
                           value_weight=tensor([[[1., 1.]], [[1., 0.]]]),
                           cf_mass=tensor([[[.2, .5]], [[.25, 0.]]]))

    def test_existing_objective_value_and_gradient_equivalence(self):
        t = self.target
        expected, old = playing_loss(self.out, t['joint'], t['values'], t['policy'], t['belief_weight'],
                                     t['value_weight'], t['policy_weight'])
        observed = terms(self.out, t, FORMULATIONS['negamix'])
        for key in old:
            torch.testing.assert_close(observed[key], old[key], rtol=0., atol=0.)
        variables = (self.logits, self.prediction)
        want = torch.autograd.grad(expected, variables, retain_graph=True)
        actual = torch.autograd.grad(sum(observed.values()), variables)
        for a, b in zip(actual, want):
            torch.testing.assert_close(a, b, rtol=0., atol=0.)

    def test_policy_public_sum_forward_kl(self):
        base = terms(self.out, self.target, FORMULATIONS['negamix'])['policy']
        summed = terms(self.out, self.target, FORMULATIONS['sog'])['policy']
        self.assertAlmostEqual(summed.item(), 1.5 * base.item())
        g = torch.autograd.grad(summed, self.logits)[0]
        self.assertEqual(g[1, 0, 1].abs().sum().item(), 0.)
        # For forward KL, each gradient is (student - teacher) / public-state count.
        torch.testing.assert_close(g[0, 0, 0], (.5 * (self.out['policy'] - self.target['policy']))[0, 0, 0])

    def test_huber_residual_and_reach_chain_rule(self):
        acts = terms(self.out, self.target, FORMULATIONS['negamix'])['value']
        self.assertAlmostEqual(acts.item(), (.5 * (.5**2 + .4**2) + 1.8 - .5) / 3)
        cfv = terms(self.out, self.target, FORMULATIONS['cfv-only'])['value']
        self.assertAlmostEqual(cfv.item(), .5 * (.1**2 + .2**2 + .45**2) / 3)
        grad = torch.autograd.grad(cfv, self.prediction)[0]
        want = self.prediction.detach() * self.target['cf_mass'].square() / 3
        torch.testing.assert_close(grad, want)
        self.assertEqual(grad[1, 0, 1].item(), 0.)


if __name__ == '__main__':
    unittest.main()
