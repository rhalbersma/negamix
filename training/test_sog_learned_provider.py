"""Native parity for the separate belief-source switch. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np
import torch

from benchmark_sog_native_reference import NNUE, read
from published_poker_tree import Leduc
from sog_native_deploy import NativeSoG
from sog_nnue_training import LeducNNUEInputs


class LearnedBeliefProvider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.inputs = LeducNNUEInputs(Leduc())
        cls.model = cls.inputs.network().eval()
        cls.model.load_state_dict(read(NNUE))
        cls.network = cls.inputs.solver(cls.model).predictor

    def test_learned_belief_torch_parity_and_input_independence(self):
        x = self.inputs
        obs = np.arange(len(x.game.seat), dtype=np.int64)
        factors = np.random.default_rng(42).random((len(obs), 2, 3))
        factors[::3, 0] = 0.
        with torch.no_grad():
            learned = self.model(x.game.features, x.chance, x.possible, x.legal, ranges=None)
        values = learned['values'].numpy()*x.game.scale
        policy = learned['policy'].numpy()[obs, x.game.seat]
        v, p = self.network.infer_batch(obs, factors, learned=True)
        np.testing.assert_allclose(v, values, rtol=0., atol=2e-13)
        np.testing.assert_allclose(p, policy, rtol=0., atol=2e-13)
        alt_v, alt_p = self.network.infer_batch(obs, factors[:, ::-1].copy(), learned=True)
        np.testing.assert_array_equal(v.view(np.uint64), alt_v.view(np.uint64))
        np.testing.assert_array_equal(p.view(np.uint64), alt_p.view(np.uint64))

    def test_both_providers_can_deploy_a_legal_policy(self):
        for learned in (False, True):
            with self.subTest(learned=learned):
                raw, work = NativeSoG(self.network, learned=learned).evaluate(33, 42)
                self.assertGreater(work.resolves, 0)
                self.assertTrue(np.all(np.isfinite(raw)))
                np.testing.assert_allclose(raw.sum(axis=-1), 1., atol=2e-15, rtol=0.)
                counts = self.inputs.procedural.counts
                np.testing.assert_array_equal(raw[np.arange(3)[None, :] >= counts[:, None]], 0.)


if __name__ == '__main__':
    unittest.main()
