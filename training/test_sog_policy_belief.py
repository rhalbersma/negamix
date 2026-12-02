"""Exact deployment differential and support regression. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np
import torch

from evaluate_sog_belief import make_agent, RESOLVERS
from negamix_cpp import replay_policy_beliefs
from published_poker_tree import Leduc
from sog_nnue_training import LeducNNUEInputs
from sog_native_deploy import NativeSoG
from witness_sog_policy_belief import HEADS


class PolicyBeliefTest(unittest.TestCase):
    def test_exact_incremental_deployment(self):
        torch.set_num_threads(1)
        chart = Leduc()
        inputs = LeducNNUEInputs(chart)
        for seed in RESOLVERS:
            gathered, _ = make_agent('A', seed, 512, chart, inputs, HEADS)
            incremental = NativeSoG(gathered.network, context='E')
            for budget in (0, 33, 300):
                for resolver in RESOLVERS:
                    with self.subTest(seed=seed, budget=budget, resolver=resolver):
                        p, work, trace = gathered.evaluate(budget, resolver, record=True)
                        q, other, different = incremental.evaluate(budget, resolver, record=True)
                        np.testing.assert_array_equal(p.view(np.uint64), q.view(np.uint64))
                        self.assertEqual(trace, different)
                        for key, value in vars(work).items():
                            if key not in ('belief_updates', 'belief_state_bytes', 'factor_table_bytes',
                                           'support_table_bytes'):
                                self.assertEqual(value, getattr(other, key), key)
                        self.assertEqual(other.factor_table_bytes, 0)
                        if budget:
                            self.assertGreater(other.belief_updates, 0)

    def test_support(self):
        root = [1., 0., 1e-50, 0., 0., 0.]
        path = [(0, [0., 1., .5]), (1, [1., .3, .7])]
        for context in 'EHL':
            result, = replay_policy_beliefs([(root, path)], context)
            self.assertEqual([x > 0. for x in result], [False, False, True, False, False, False])


if __name__ == '__main__':
    unittest.main()
