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


CONFIGS = [dict(nested_iterations=32, adaptive=dict(rule=0, low=8, check=8, tolerance=1e-2, replay_log=True)),
           dict(nested_iterations=32, provisional_tolerance=1e-2, adaptive=dict(rule=-1, replay_log=True)),
           dict(nested_iterations=32, nested_tolerance=1e-3, nested_check=8, adaptive=dict(rule=-1, replay_log=True)),
           dict(nested_iterations=32, adaptive=dict(rule=-1, replay_log=True))]


class Replay(unittest.TestCase):
    def test_log_replay_equals_the_materialized_oracle_bitwise(self):
        for name, horizon, rounds in (('kuhn', 'd1', 24), ('kuhn13', 'd2', 16), ('leduc', 'round', 12), ('leduc', 'd4', 8),
                                      ('ld6', 'd4', 2)):
            for kw in CONFIGS:
                for topology in ('procedural', 'materialized'):
                    with self.subTest(game=name, horizon=horizon, config=kw, topology=topology):
                        s = ns.Search(name, topology, horizon, 'nested', **kw)
                        s.advance(rounds)
                        self.assertEqual(s.stitch_replay().tobytes(), s.stitch_accumulated().tobytes())

    def test_replay_without_the_oracle(self):
        kw = CONFIGS[0]
        a = ns.Search('leduc', 'procedural', 'round', 'nested', **kw)
        b = ns.Search('leduc', 'procedural', 'round', 'nested',
                      **dict(kw, adaptive=dict(kw['adaptive'], oracle=False)))
        a.advance(10)
        b.advance(10)
        self.assertEqual(b.memory()['continuation_average'], 0)
        self.assertEqual(b.replay_info()['accumulated_allocated_bytes'], 0)
        self.assertEqual(b.stitch_replay().tobytes(), a.stitch_accumulated().tobytes())
        for k in ('current', 'regret', 'average', 'innovation'):  # the trajectory does not depend on the oracle
            self.assertEqual(a.state()[k].tobytes(), b.state()[k].tobytes())

    def test_resume_keeps_the_replay_log(self):
        kw = CONFIGS[0]
        a = ns.Search('leduc', 'materialized', 'd2', 'nested', **kw)
        a.advance(10)
        b = ns.Search('leduc', 'materialized', 'd2', 'nested', **kw)
        b.advance(5)
        st = b.state()
        c = ns.Search('leduc', 'materialized', 'd2', 'nested', **kw)
        c.set_state(st['current'], st['regret'], st['average'], st['innovation'], st['clock'], st['rounds'],
                    evaluator=st['evaluator'], work=st['work'])
        c.advance(5)
        self.assertEqual(c.stitch_replay().tobytes(), a.stitch_replay().tobytes())
        self.assertEqual(c.replay_info()['log_bytes'], a.replay_info()['log_bytes'])

    def test_rerun_and_query_time_replay(self):
        kw = dict(nested_iterations=32, adaptive=dict(rule=0, low=8, check=8, tolerance=1e-2))
        a = ns.Search('leduc', 'materialized', 'd3', 'nested', **kw)
        a.advance(10)
        full = a.stitch_accumulated()
        # deterministic re-run (no stored history) reproduces the deployed profile
        b = ns.Search('leduc', 'materialized', 'd3', 'nested', **kw)
        b.advance(10)
        self.assertEqual(b.stitch_accumulated().tobytes(), full.tobytes())
        # query-time: accumulate one boundary state only; its continuation rows match the full deployment
        boundary = a.info()['boundary']
        paths, groups = ns.game_info('leduc')['paths'], ns.game_info('leduc')['groups']
        for target in (0, len(boundary) - 1):
            q = ns.Search('leduc', 'materialized', 'd3', 'nested', **kw)
            q.set_accumulation([1 if k == target else 0 for k in range(len(boundary))])
            q.advance(10)
            allocated = q.replay_info()['accumulated_allocated_bytes']  # before deployment allocates the output
            self.assertLess(allocated, a.replay_info()['accumulated_allocated_bytes'] / 2)
            part = q.stitch_accumulated()
            base = tuple(paths[boundary[target]['observation']])
            rows = [i for i in range(len(groups)) if tuple(paths[groups[i, 0]])[:len(base)] == base]
            self.assertEqual(part[rows].tobytes(), full[rows].tobytes())


if __name__ == '__main__':
    unittest.main()
