# SPDX-License-Identifier: BSL-1.0
import unittest

from calibration_window_report import describe


class CalibrationWindowReportTest(unittest.TestCase):
    def test_paired_temporal_statistics(self):
        rows = [{'own': .004, 'teacher': .001},
                {'own': .001, 'teacher': .003},
                {'own': .002, 'teacher': .001}]
        result = describe(rows, ('teacher', 'own'), 1000)
        self.assertEqual(result['endpoint'], 2.)
        self.assertEqual(result['window_max'], 4.)
        self.assertEqual(result['window_median'], 3.)
        self.assertEqual(result['worst_context'], 'own')
        self.assertEqual(result['contexts']['own']['median'], 2.)
