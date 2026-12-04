# SPDX-License-Identifier: BSL-1.0
import unittest

import numpy as np

from audit_lp3_e_current_prediction import last_at_or_above, plan_mean, round_lambda
from cfr_optimizer import SCHEDULES, advance, state_from
from closed_loop_graph import MaterializedBackend
from generic_neural_tree import policy


class PredictionStrengthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = MaterializedBackend('kuhn')
        tree, counts = cls.backend.game.tree, cls.backend.counts
        uniform = policy(np.ones((len(counts), tree[-1])), counts)
        cls.start = state_from(uniform, regret_mass=0.)

    def run_rounds(self, lam, rounds=40):
        s = SCHEDULES['pdcfr+']
        state = tuple(x.copy() for x in self.start)
        for k in range(1, rounds + 1):
            round_lambda(*state, self.backend.game.tree, s.alpha, s.damping, s.gamma, k, lam)
        return state

    def test_full_strength_is_pdcfr_plus_bit_for_bit(self):
        reference = tuple(x.copy() for x in self.start)
        advance(reference, self.backend.game.tree, SCHEDULES['pdcfr+'], 0, 40)
        for mine, theirs in zip(self.run_rounds(1.), reference):
            self.assertTrue(np.array_equal(mine, theirs))

    def test_weaker_prediction_changes_only_the_policy_path(self):
        state = self.run_rounds(.5)
        self.assertTrue(np.all(state[1] >= 0.))
        np.testing.assert_allclose(state[0][:, :2].sum(1), 1.)

    def test_plan_mean_of_identical_iterates(self):
        state = self.run_rounds(1.)
        tree, counts = self.backend.game.tree, self.backend.counts
        self.assertAlmostEqual(self.backend.exploit(plan_mean(state[0], state[0], tree, counts)),
                               self.backend.exploit(state[0]), places=12)

    def test_last_at_or_above(self):
        self.assertEqual(last_at_or_above([2., .5, 1., .2], 1.), 2)
        self.assertEqual(last_at_or_above([.2, .1], 1.), -1)


if __name__ == '__main__':
    unittest.main()
