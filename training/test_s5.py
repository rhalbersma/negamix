# SPDX-License-Identifier: BSL-1.0
"""S5 invariants: outcome instrumentation (S5-0), exact replay (S5a) and compact commitments (S5b)."""

import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from compact_commitments import Exact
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


def commitment_search(name, horizon, **extra):
    adaptive = dict(rule=0, low=8, check=8, tolerance=1e-2, commitments=True)
    adaptive.update(extra)
    return ns.Search(name, 'materialized', horizon, 'nested', nested_iterations=32, adaptive=adaptive)


def running_bounds(search, E, p):
    out = {}
    for k, b in enumerate(search.info()['boundary']):
        c = search.commitments()[k]
        for r in (0, 1):
            ub = c[f'bound{r}'] / c[f'weight{r}']
            out[(b['observation'], r)] = {int(ch): float(ub[t]) for t, ch in enumerate(b[f'channels{1 - r}'])}
    return out


class Commitments(unittest.TestCase):
    def test_instrumentation_does_not_change_the_trajectory_and_resumes(self):
        a = commitment_search('leduc', 'round', commitments=False)
        b = commitment_search('leduc', 'round')
        a.advance(12)
        b.advance(12)
        for k in ('current', 'regret', 'average', 'innovation'):
            self.assertEqual(a.state()[k].tobytes(), b.state()[k].tobytes())
        self.assertEqual(a.stitch_accumulated().tobytes(), b.stitch_accumulated().tobytes())
        c = commitment_search('leduc', 'round')
        c.advance(6)
        st = c.state()
        d = commitment_search('leduc', 'round')
        d.set_state(st['current'], st['regret'], st['average'], st['innovation'], st['clock'], st['rounds'],
                    evaluator=st['evaluator'], work=st['work'])
        d.advance(6)
        for x, y in zip(b.commitments(), d.commitments()):
            self.assertEqual(x['bound0'].tobytes(), y['bound0'].tobytes())
            self.assertEqual(x['bound1'].tobytes(), y['bound1'].tobytes())

    def test_typed_values_decompose_the_best_response(self):
        for name, horizon in (('kuhn', 'd1'), ('leduc', 'd2'), ('leduc', 'd4')):
            s = commitment_search(name, horizon)
            s.advance(9)
            p = s.stitch_accumulated()
            E = Exact(name)
            boundary = [b['observation'] for b in s.info()['boundary']]
            br = ns.best_responses(name, p)
            for d in (0, 1):
                values = {o: E.opponent_values(p, o, 1 - d) for o in boundary}
                self.assertAlmostEqual(E.trunk_best_response(p, d, boundary, values), br[d], places=13)

    def test_running_bound_is_exact_after_one_round_and_an_upper_bound_after(self):
        for name, horizon in (('kuhn', 'd1'), ('leduc', 'd2'), ('leduc', 'round')):
            s = commitment_search(name, horizon)
            E = Exact(name)
            for rounds in (1, 15):
                s.advance(rounds - s.rounds)
                p = s.stitch_accumulated()
                for (o, r), U in running_bounds(s, E, p).items():
                    v = E.opponent_values(p, o, r)
                    for c in set(v) | set(U):
                        if rounds == 1:
                            self.assertAlmostEqual(U.get(c, 0.), v.get(c, 0.), places=14)
                        else:
                            self.assertGreaterEqual(U.get(c, 0.) - v.get(c, 0.), -1e-14)

    def test_lp_witness_meets_the_commitment_per_type(self):
        for name, horizon in (('kuhn', 'd1'), ('kuhn13', 'd2')):
            s = commitment_search(name, horizon)
            s.advance(20)
            p = s.stitch_accumulated()
            E = Exact(name)
            boundary = [b['observation'] for b in s.info()['boundary']]
            q = p.copy()
            for o in boundary:
                row, _ = E.under(o)
                for r in (0, 1):
                    U = E.opponent_values(p, o, r)
                    w, eps, _ = E.witness(p, o, r, U)
                    self.assertLessEqual(eps, 1e-12)
                    q[row & (E.seats == r)] = w[row & (E.seats == r)]
            for o in boundary:  # exact per-type check of the assembled profile
                for r in (0, 1):
                    U, v = E.opponent_values(p, o, r), E.opponent_values(q, o, r)
                    for c in set(U) | set(v):
                        self.assertLessEqual(v.get(c, 0.) - U.get(c, 0.), 1e-12)
            # fixed-trunk monotonicity: neither seat's best-response value can rise
            for x, y in zip(ns.best_responses(name, q), ns.best_responses(name, p)):
                self.assertLessEqual(x, y + 1e-12)
            # the running bound gives an exact certificate for its own witness
            R = running_bounds(s, E, p)
            q = p.copy()
            for o in boundary:
                row, _ = E.under(o)
                for r in (0, 1):
                    w, _, _ = E.witness(p, o, r, R[(o, r)])
                    q[row & (E.seats == r)] = w[row & (E.seats == r)]
            br = ns.best_responses(name, q)
            for d in (0, 1):
                cert = E.trunk_best_response(p, d, boundary, {o: R[(o, 1 - d)] for o in boundary})
                self.assertLessEqual(br[d], cert + 1e-12)


if __name__ == '__main__':
    unittest.main()
