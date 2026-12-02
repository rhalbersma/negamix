# SPDX-License-Identifier: BSL-1.0
"""Check support, round-trip strategic identity and belief-head supervision."""

import unittest

import numpy as np
import torch

from mia import START, TOP, Turn, equilibrium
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

    def test_exact_input_still_supervises_learned_belief(self):
        net = NegamixNNUE(self.encoder.num_features, TYPES, ACTIONS, joint_input=False,
                          independent_chance=True).double().initialize(30000)
        ids = torch.tensor([self.encoder.roller[START, 0]])
        _, terms = loss_for(self.encoder, net, ids, self.target)
        terms['belief'].backward()
        self.assertGreater(float(net.belief.bias.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
