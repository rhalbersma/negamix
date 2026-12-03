# SPDX-License-Identifier: BSL-1.0
import json
import unittest

import numpy as np

from calibration_native_teacher import NativePhaseBTeacher
from closed_loop_graph import MaterializedBackend
from cpp_backend import load
from four_quadrant_cfr import initial

try:
    load()
except ImportError:
    AVAILABLE = False
else:
    AVAILABLE = True


@unittest.skipUnless(AVAILABLE, 'native extension is required')
class NativeTeacherTest(unittest.TestCase):
    def test_exact_parity_and_resume(self):
        for name in ('pennies', 'kuhn', 'lp3', 'ld6'):
            base = MaterializedBackend(name)
            width = base.game.tree[-1]
            for schedule in ('pdcfr+', 'b', 'bh'):
                with self.subTest(game=name, optimizer=schedule):
                    uninterrupted = NativePhaseBTeacher(base, name, schedule)
                    split = NativePhaseBTeacher(base, name, schedule)
                    expected = initial(base.counts, width)
                    actual = tuple(array.copy() for array in expected)
                    uninterrupted.advance(expected, 0, 7)
                    split.advance(actual, 0, 3)
                    resumed = NativePhaseBTeacher(base, name, schedule)
                    resumed.restore(json.loads(json.dumps(split.snapshot())), 3)
                    resumed.advance(actual, 3, 7)
                    self.assertEqual(resumed.snapshot(), uninterrupted.snapshot())
                    for received, reference in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(received.view(np.uint64), reference.view(np.uint64))

                    if schedule == 'pdcfr+':
                        control = initial(base.counts, width)
                        base.advance(control, 0, 7)
                        for received, reference in zip(actual, control, strict=True):
                            np.testing.assert_array_equal(received.view(np.uint64), reference.view(np.uint64))
                    else:
                        reference = load().Game('leduc' if name == 'lp3' else name, 'materialized')
                        direct = initial(base.counts, width)
                        budget = load().PredictionBudget()
                        reference.advance_guarded(*direct, 7, budget, resumed.schedule)
                        self.assertEqual(budget.snapshot(), resumed.budget.snapshot())
                        for received, target in zip(actual, direct, strict=True):
                            np.testing.assert_array_equal(received.view(np.uint64), target.view(np.uint64))
