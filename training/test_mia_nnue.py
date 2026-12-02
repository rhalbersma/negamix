# SPDX-License-Identifier: BSL-1.0
"""Check support, round-trip strategic identity and belief-head supervision."""

import unittest

import numpy as np
import torch

from mia import PROBABILITIES, START, TOP, Turn, equilibrium, profile_values, states
from mia_cfr import sender_flow
from mia_nnue import ACTIONS, TYPES, Encoder, loss_for
from negamix_nnue import NegamixNNUE


class MiaNNUETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.encoder = Encoder()
        values, cls.teacher, _ = equilibrium()
        cls.target = cls.encoder.targets(cls.teacher, values)

    def test_round_trip_and_exact_masks(self):
        actual = self.encoder.decode(self.target.policy)
        for key in actual:
            for a, b in zip(actual[key], self.teacher[key]):
                np.testing.assert_array_equal(a, b)
            turn = Turn(*key)
            p, d = actual[key]
            self.assertTrue(np.all(p[-1, :, -1] == 0))
            self.assertTrue(np.all(d[:, -1] == 1))
            self.assertTrue(self.encoder.legal[self.encoder.receiver[key, turn.throws-1, TOP], 0])
        self.assertEqual(len(self.encoder.rows), 1446)

    def test_reach_and_value_conservation_for_each_entry(self):
        values = profile_values(self.teacher)
        target = self.encoder.targets(self.teacher, values)
        for key in states():
            turn = Turn(*key)
            p, d = self.teacher[key]
            entry = self.encoder.roller[key, 0]
            first = target.value[entry, 0].numpy()
            self.assertAlmostEqual(PROBABILITIES @ first, values[key], places=14)
            self.assertAlmostEqual(float(target.value[entry, 1, 0]), -values[key], places=14)
            flux, _, signals = sender_flow(p, turn.challenge(), PROBABILITIES)
            carry = 1.
            for j in range(turn.throws):
                np.testing.assert_allclose(flux[j].sum(axis=-1), carry*PROBABILITIES, atol=2e-16, rtol=0)
                for m in range(turn.first, TOP+1):
                    i = m-turn.first
                    row = self.encoder.receiver[key, j, m]
                    accept = 0. if m == TOP else -values[m, j+1]
                    expected = d[j, i]*turn.challenge()[:, i] + (1.-d[j, i])*accept
                    np.testing.assert_array_equal(target.value[row, 0], expected)
                    if signals[j, i] > 0.:
                        posterior = flux[j, :, i]/signals[j, i]
                        np.testing.assert_array_equal(target.belief[row, 0], posterior)
                        self.assertAlmostEqual(float(target.value[row, 1, 0]), -posterior@expected, places=14)
                    else:
                        self.assertEqual(float(target.bw[row]), 0.)
                        self.assertEqual(float(target.vw[row, 1, 0]), 0.)
                carry = flux[j, :, -1].sum()
            self.assertAlmostEqual(float(signals.sum()), 1., places=14)

    def test_exact_input_still_supervises_learned_belief(self):
        net = NegamixNNUE(self.encoder.num_features, TYPES, ACTIONS, joint_input=False,
                          independent_chance=True).double().initialize(30000)
        ids = torch.tensor([self.encoder.roller[START, 0]])
        _, terms = loss_for(self.encoder, net, ids, self.target)
        terms['belief'].backward()
        self.assertGreater(float(net.belief.bias.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
