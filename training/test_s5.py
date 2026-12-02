# SPDX-License-Identifier: BSL-1.0
"""S5 invariants: outcome instrumentation (S5-0) does not change trajectories and classifies correctly."""

import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from native_search import load

ns = load()
ROOT = Path(__file__).resolve().parent.parent
S4 = ROOT / 'results' / 'native-search' / 's4' / 'raw'


def s4_trace(name):
    with gzip.open(S4 / f'{name}.jsonl.gz', 'rt') as f:
        return [json.loads(line) for line in f]


class Instrumentation(unittest.TestCase):
    def test_trajectory_equals_the_archived_s4_reference(self):
        trace = {r['rounds']: r for r in s4_trace('leduc-round-fixed16-t1e-2')}
        search = ns.Search('leduc', 'materialized', 'round', 'nested', nested_iterations=256,
                           adaptive=dict(rule=0, low=16, tolerance=1e-2))
        done = 0
        for mark in (1, 2, 4, 8, 16, 32, 64):
            search.advance(mark - done)
            done = mark
            self.assertEqual(ns.exploit('leduc', search.stitch_accumulated()), trace[mark]['exploit_deployed'])
            self.assertEqual(ns.exploit('leduc', search.stitch(False)), trace[mark]['exploit_current'])
            self.assertEqual(search.work()['nested_iterations'], trace[mark]['work']['nested_iterations'])

    def test_outcome_classification(self):
        for kw in (dict(adaptive=dict(rule=0, low=16, tolerance=1e-2)), dict(nested_tolerance=1e-3, nested_check=16),
                   dict(provisional_tolerance=1e-2), dict()):
            s = ns.Search('leduc', 'materialized', 'd4', 'nested', nested_iterations=64, **kw)
            s.advance(16)
            log = s.evaluation_log()
            kind, gap, tol, it = log['kind'], log['gap'], log['tolerance'], log['iterations']
            w = s.work()
            self.assertEqual(len(kind), 2 * 16 * len(s.info()['boundary']))  # one entry per state and seat update
            self.assertTrue(np.all(gap[(kind <= 2)] <= tol[(kind <= 2)]))  # accepted / satisfied: gap <= tau
            self.assertTrue(np.all(gap[kind == 3] > tol[kind == 3]))         # exhausted: gap > tau
            self.assertTrue(np.all(it[(kind >= 2) & (kind <= 4)] == 64))      # run to the maximum
            self.assertTrue(np.all(it[kind == 1] < 64))
            self.assertEqual(int(np.sum(kind == 3)), w['max_exhausted'])
            self.assertEqual(int(np.sum(kind == 2)), w['max_satisfied'])
            self.assertEqual(int(np.sum(kind == 4)), w['max_untested'])
            self.assertEqual(w['exhausted_gap_max'], float(gap[kind == 3].max()) if np.any(kind == 3) else 0.)


if __name__ == '__main__':
    unittest.main()
