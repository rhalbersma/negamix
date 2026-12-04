# SPDX-License-Identifier: BSL-1.0
import base64
import hashlib
import json
import unittest

import numpy as np

from audit_lp3_e_current import (LocalBlobs, describe_series, first_window, longest_below, max_difference,
                                 regret_matching, tensors_equal)


class WindowStatisticsTest(unittest.TestCase):
    def test_longest_run_and_first_window(self):
        values = [2., .5, .5, 3., .1, .2, .3, 1., .9]
        self.assertEqual(longest_below(values, 1.), (3, 4))
        self.assertEqual(first_window(values, 1., 3), 6)
        self.assertIsNone(first_window(values, 1., 4))
        self.assertEqual(longest_below([1., 1.], 1.), (0, 0))   # the gate is strict

    def test_describe_series(self):
        rounds = np.arange(1, 9)
        per_round = np.array([5., 4., 2., .5, .4, .3, .2, .1])
        result = describe_series(rounds, per_round, rounds[1::2], per_round[1::2], window=2, batch=2)
        self.assertEqual(result['last_round_at_or_above'], 3)
        self.assertEqual(result['longest_rounds_below'], 5)
        self.assertEqual(result['longest_rounds_below_start'], 4)
        self.assertEqual(result['longest_windows_equivalent'], 5/4)
        self.assertEqual(result['first_window_end_round'], 6)
        self.assertEqual(result['first_window_end_fit'], 3)
        self.assertEqual(result['fraction_rounds_below'], 5/8)


class ArtifactTest(unittest.TestCase):
    def test_local_blob_hash_matches_git(self):
        data = b'calibration payload'
        blobs = LocalBlobs()
        payload = json.dumps(dict(content=base64.b64encode(data).decode(), encoding='base64')).encode()
        answer = json.loads(blobs.check_output(['gh', 'api', 'repos/rhalbersma/negamix/git/blobs', '--input', '-'],
                                               input=payload))
        self.assertEqual(answer['sha'], hashlib.sha1(b'blob 19\0' + data).hexdigest())
        self.assertEqual(blobs.payloads[answer['sha']], data)

    def test_structure_comparison(self):
        a = dict(x=np.array([1., 2.]), y=[np.zeros(2), 3])
        b = dict(x=np.array([1., 2. + 1e-12]), y=[np.zeros(2), 3])
        self.assertFalse(tensors_equal(a, b))
        self.assertTrue(tensors_equal(a, a))
        self.assertAlmostEqual(max_difference(a, b), 1e-12, delta=1e-15)


class RegretMatchingTest(unittest.TestCase):
    def test_positive_part_and_uniform_fallback(self):
        regret = np.array([[2., -1., 2.], [-1., -2., 0.], [0., 3., 0.]])
        counts = np.array([3, 2, 2])
        p = regret_matching(regret, counts)
        np.testing.assert_allclose(p, [[.5, 0., .5], [.5, .5, 0.], [0., 1., 0.]])


if __name__ == '__main__':
    unittest.main()
