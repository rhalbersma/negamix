# SPDX-License-Identifier: BSL-1.0
"""Independent checks for continuation scheduling on the reduced DAG."""

import unittest

import numpy as np

from mia import START, Turn, states
from mia_autonomous import Learner


class ContinuationScheduleTest(unittest.TestCase):
    def test_autonomous_rejects_lp_input(self):
        for method in ('bottom-up', 'simultaneous', 'depth-first'):
            with self.assertRaises(ValueError):
                Learner('bh', method, dict.fromkeys(states(), 0.))

    def test_jacobi_uses_previous_values(self):
        trial = Learner('bh', 'simultaneous')
        trial.step(1)
        self.assertEqual(trial.calls, 61)
        np.testing.assert_equal(trial.used[START], 0.)
        previous = trial.values.copy()
        trial.step(2)
        np.testing.assert_array_equal(trial.used[START], Turn(*START).continuation(previous))
        self.assertEqual(set(trial.clocks.values()), {2})

    def test_depth_first_shares_children_and_agrees_with_ordered_induction(self):
        child_first = Learner('bh', 'depth-first')
        ordered = Learner('bh', 'bottom-up')
        child_first.step(3)
        ordered.step(3)
        self.assertEqual(child_first.calls, 61)
        self.assertEqual(child_first.backups, 61)
        self.assertEqual(child_first.cache_hits, 1200-60)
        self.assertEqual(set(child_first.clocks.values()), {3})
        self.assertEqual(child_first.values, ordered.values)
        for key in states():
            for a, b in zip(child_first.profiles(True)[key], ordered.profiles(True)[key]):
                np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
