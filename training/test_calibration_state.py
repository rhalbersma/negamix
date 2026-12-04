# SPDX-License-Identifier: BSL-1.0
import math
import tempfile
import unittest
from pathlib import Path

from calibration_state import CONTEXTS, WINDOW, component, paired_gate, verified, window_result
from report_calibration import pareto


class GateTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict.fromkeys(CONTEXTS, .3) | {'fit': fit, 'adam_steps': 128 * fit}
                     for fit in range(1, WINDOW + 1)]

    def test_strict_worst_not_final(self):
        self.assertTrue(window_result(self.rows, CONTEXTS, 1)['passed'])
        self.rows[7][CONTEXTS[-1]] = 1
        self.assertFalse(window_result(self.rows, CONTEXTS, 1)['passed'])
        self.assertTrue(window_result(self.rows, CONTEXTS[:-1], 1)['passed'])

    def test_both_seeds(self):
        self.assertFalse(paired_gate({0: self.rows}, CONTEXTS, 1)['passed'])
        self.assertTrue(paired_gate({0: self.rows, 42: self.rows}, CONTEXTS, 1)['passed'])

    def test_rejects_clock_gaps_and_nonfinite(self):
        self.rows[5]['adam_steps'] = self.rows[6]['adam_steps']
        self.assertFalse(window_result(self.rows, CONTEXTS, 1)['passed'])
        self.rows[5]['adam_steps'] = 128 * 6
        self.rows[5][CONTEXTS[0]] = math.nan
        self.assertFalse(window_result(self.rows, CONTEXTS, 1)['passed'])
        self.assertFalse(window_result(self.rows[1:], CONTEXTS, 1)['passed'])

    def test_artifact_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'artifact'
            data.write_bytes(b'original')
            evidence = component(data, root)
            self.assertEqual(verified(root, evidence), data.resolve())
            data.write_bytes(b'updated')
            with self.assertRaises(ValueError):
                verified(root, evidence)

    def test_pareto_keeps_tradeoffs(self):
        points = [{'cost': 1, 'error': 2}, {'cost': 2, 'error': 1}, {'cost': 2, 'error': 2}]
        self.assertEqual(pareto(points, ('cost', 'error')), points[:2])


if __name__ == '__main__':
    unittest.main()
