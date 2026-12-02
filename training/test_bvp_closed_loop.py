"""Belief-value-policy NNUE in the closed loop. BSL-1.0."""

import unittest

import torch

from bvp_closed_loop import STAGES, BVPLoop, playing
from closed_loop_cfr import ClosedLoop, Experiment


class BeliefValuePolicy(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_control_stage_is_bitwise_the_policy_only_run(self):
        cfg = Experiment('kuhn', 0, 'sparse', 16, adam='persistent')
        a, b = ClosedLoop(cfg), BVPLoop(cfg, STAGES['control'])
        for _ in range(3):
            a.update()
            b.update()
        for x, y in zip(a.average_net.parameters(), b.average_net.parameters()):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(all((x == y).all() for x, y in zip(a.state, b.state)))

    def test_global_policy_ignores_beliefs_and_exact_override_reaches_only_the_conditioned_stage(self):
        run = BVPLoop(Experiment('leduc', 0, 'sparse', 16, adam='persistent'), STAGES['joint'])
        net, f = run.average_net, run.game.features
        with torch.no_grad():
            learned = playing(net, f)
            exact = playing(net, f, torch.full_like(learned['log_belief'], 0.).masked_fill(~f.valid_deals, 0.) +
                            f.valid_deals.double()/f.valid_deals.double().sum(1, keepdim=True))
            reference = net(f).policy
        self.assertTrue(torch.equal(learned['policy'], reference))     # identical to the policy-only forward
        self.assertTrue(torch.equal(learned['policy'], exact['policy']))
        self.assertTrue(torch.equal(learned['log_belief'], exact['log_belief']))
        self.assertFalse(torch.equal(learned['value'], exact['value']))

    def test_inputs_are_public_tokens_only(self):
        run = BVPLoop(Experiment('kuhn', 0, 'sparse', 16, adam='persistent'), STAGES['joint'])
        self.assertEqual(run.average_net.dense1.in_features, 512)          # accumulators only, no ranges
        self.assertEqual(run.average_net.dense_b.in_features, 64 + run.game.channels**2)


if __name__ == '__main__':
    unittest.main()
