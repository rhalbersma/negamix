# SPDX-License-Identifier: BSL-1.0
"""Differential checks against the independent Python cash-game reference."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mia import PROBABILITIES, START, Turn, best_response_interval, equilibrium, states
from mia_autonomous import Learner
from mia_cfr import MODES, initial, sender_flow, sender_q
try:
    from mia_native import advance, load, native, native_interval, save
except ImportError:
    native = None


@unittest.skipIf(native is None, 'native Mia extension is unavailable')
class NativeMiaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values, cls.teacher, _ = equilibrium()

    def test_feedback_all_reduced_turns(self):
        for key in states():
            turn = Turn(*key)
            p, y, *_ = initial(turn.throws, turn.claims)
            contest, continuation = turn.challenge(), turn.continuation(self.values).astype(np.float64)
            x, d, mass = native.feedback(p, y, contest, continuation, PROBABILITIES)
            _, challenged, reach = sender_flow(p, contest, PROBABILITIES)
            np.testing.assert_array_equal(x, sender_q(p, y, contest, continuation, PROBABILITIES))
            np.testing.assert_array_equal(mass, reach)
            np.testing.assert_array_equal(d, np.stack((-challenged, -reach*continuation), axis=-1))

    def test_native_both_policies_against_python_for_all_modes(self):
        for mode in MODES:
            py = Learner(mode, 'depth-first')
            cpp = Learner(mode, 'depth-first', kernel=advance)
            for horizon in (1, 4, 17, 64, 256):
                py.step(horizon)
                cpp.step(horizon)
                for key in states():
                    for a, b in zip(py.tables[key], cpp.tables[key], strict=True):
                        np.testing.assert_allclose(a, b, atol=3e-13, rtol=3e-13,
                                                   err_msg=f'{key}, {mode}, {horizon}')
                    np.testing.assert_array_equal(py.accepted[key], cpp.accepted[key])
                    self.assertAlmostEqual(py.account[key], cpp.account[key], places=13)
            for avg in (False, True):
                np.testing.assert_allclose(native_interval(cpp.profiles(avg)),
                                           best_response_interval(py.profiles(avg)), atol=3e-14, rtol=0)

    def test_near_equilibrium_exercises_fallback(self):
        cpp = Learner('bh', 'pinned', self.values, kernel=advance)
        for key, (p, d) in self.teacher.items():
            cpp.tables[key][0][:] = p
            cpp.tables[key][1][:] = np.stack((d, 1-d), axis=-1)
        cpp.step(128)
        choices = np.sum(list(cpp.accepted.values()), axis=0)
        self.assertGreater(choices[2], 0)
        self.assertEqual(choices.sum(), 128*len(states()))
        self.assertGreaterEqual(min(cpp.account.values()), 0.)

    def test_resume_is_bitwise_and_rationally_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'resume.npz'
            original = Learner('bh', 'depth-first', kernel=advance)
            original.step(7)
            save(original, checkpoint)
            resumed = load(checkpoint)
            original.step(32)
            resumed.step(32)
            self.assertEqual(original.clocks, resumed.clocks)
            self.assertEqual(original.account, resumed.account)
            self.assertEqual(original.values, resumed.values)
            for key in states():
                for a, b in zip(original.tables[key], resumed.tables[key], strict=True):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(original.accepted[key], resumed.accepted[key])
            lo, hi = best_response_interval(resumed.profiles(True), exact=True)
            np.testing.assert_allclose(native_interval(resumed.profiles(True)), [float(lo), float(hi)],
                                       atol=3e-14, rtol=0)
            self.assertTrue(lo <= self.values[START] <= hi)


if __name__ == '__main__':
    unittest.main()
