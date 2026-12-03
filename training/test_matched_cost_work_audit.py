# SPDX-License-Identifier: BSL-1.0
"""The P1 counter-mapping audit (G-WORK) of the matched-cost harness: smoke inputs only, seconds.

Covered: the reference traversal against hand counts (KP3 d1), the H1 mapping against the reference on KP3 and LP3
round, the negative controls (deliberately wrong mappings, among them the mapping of 581228b, must fail), the S(4)
C5 visit counter, the adapter's refusal outside the H1 structure, and the gate: G-WORK passes on the committed
evidence and fails on failing, incomplete or stale evidence. Needs cpp-ext/build (extension 0.2.0).
"""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import matched_cost_gates as gates
import matched_cost_h1 as h1
import matched_cost_work_audit as audit
from native_s0_driver import InvalidReport


class ReferenceTraversal(unittest.TestCase):
    def test_kp3_d1_hand_counts(self):
        # 6 deals; a deal's tree: root decision, after check (P1: check | bet -> P0: fold | call), after bet (P1:
        # fold | call): 4 decisions + 5 terminals. d1 cuts both P1 decisions.
        ref = audit.Reference('kuhn', 'd1')
        self.assertEqual(ref.full, dict(histories=1 + 6*9, rows=12, public_decisions=4))
        self.assertEqual(ref.prefix, dict(histories=1 + 6 + 12, rows=[3, 0]))
        self.assertEqual(ref.boundary[(0,)], dict(histories=6, continuation=6*5, rows=[3, 3], subtree=2, levels=2))
        self.assertEqual(ref.boundary[(1,)], dict(histories=6, continuation=6*3, rows=[0, 3], subtree=1, levels=1))
        self.assertEqual(ref.setup('materialized'), (2*19 + 2*48, 2*19 + 48))
        self.assertEqual(ref.setup('procedural'), (19 + 48, 19 + 48))

    def test_solve_schedule(self):
        ref = audit.Reference('kuhn', 'd1')
        conf = dict(check=16, iterations=256)
        # one round: (0,) accepted at 32 (checks 16, 32: 2*32 + 2*2 passes), (1,) unreached (256 + 15 checks + final),
        # then (0,) accepted candidate and (1,) accepted at 16
        evals = [(1, (0,), 1, 32), (1, (1,), 5, 256), (1, (0,), 7, 0), (1, (1,), 1, 16)]
        cands = [(1, (0,), False), (1, (1,), False), (1, (0,), True), (1, (1,), False)]
        e = ref.expect(conf, 1, evals, cands)
        self.assertEqual(e['problems'], [])
        self.assertEqual(e['engine']['nested_histories'], 30*(64 + 4) + 18*(512 + 30 + 2) + 18*(32 + 2))
        self.assertEqual(e['engine']['provisional_histories'], 2*(30 + 18 + 30 + 18))
        self.assertEqual(e['units']['commitment'], 30 + 18 + 30 + 18)
        self.assertEqual(e['engine']['nested_rows_updated'], 32*6 + 256*3 + 16*3)
        self.assertEqual(e['units']['interventions'], 3)
        off = ref.expect(conf, 1, [(1, (0,), 1, 40)] + evals[1:], cands)
        self.assertTrue(any('check schedule' in p for p in off['problems']))


class NativeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kp3, cls.kp3_snaps = audit.run_case('kp3', audit.CASES['kp3'])

    def test_kp3_h1_configuration_passes(self):
        self.assertEqual(self.kp3['status'], 'pass', json.dumps(self.kp3['problems']))
        self.assertEqual(self.kp3['config']['tau'], 2e-4)
        for row in self.kp3['rows']:
            self.assertEqual(row['mismatches'], {})
            hv = row['mapped']['history_visits']
            self.assertEqual(hv['total'], sum(hv[k] for k in h1.HISTORY_COMPONENTS))
            self.assertGreater(hv['boundary'], 0)
            self.assertGreater(hv['commitment'], 0)
        s = self.kp3['setup']
        self.assertEqual(s['engine_at_construction'], s['reference_engine_convention'])
        self.assertEqual(s['unreported_by_convention'], 48)        # the continuation forests' materialization walks

    def test_negative_controls_fail(self):
        ctl = audit.controls({'kp3': self.kp3_snaps})
        for name, c in ctl.items():
            self.assertTrue(c['detected'], name)
        # the mapping before this audit (581228b): no boundary request and no commitment pass in the total
        before, after, nb, na, units = self.kp3_snaps[0]
        old = audit.CONTROLS['pre-audit-581228b'](before, after, nb, na)
        bad = {k for k, _, _ in audit.compare(units, old)}
        self.assertTrue({'history_visits.total', 'boundary', 'commitment'} <= bad, bad)
        self.assertEqual(audit.compare(units, audit.h1_mapping(before, after, nb, na)), [])

    def test_lp3_round_passes(self):
        lp3, _ = audit.run_case('lp3-round', audit.CASES['lp3-round'])
        self.assertEqual(lp3['status'], 'pass', json.dumps(lp3['problems']))
        kinds = set()
        for row in lp3['rows']:
            kinds |= set(row['events']['kinds'])
        self.assertTrue({'1', '3', '5'} <= kinds)          # early acceptance, exhausted, unreached solves

    def test_adapter_refuses_outside_the_h1_structure(self):
        before, after, nb, na, _ = self.kp3_snaps[0]
        bad = dict(after, provisional_evaluations=after['provisional_evaluations'] + 1)
        with self.assertRaises(InvalidReport):
            h1.work_units(before, bad, nb, na)


class S4(unittest.TestCase):
    def test_c5_visit_counter(self):
        try:
            audit.load_s4()
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            self.skipTest(f'S(4) source blob unavailable: {exc}')
        out = audit.run_s4()
        self.assertEqual(out['status'], 'pass', out['problems'])
        self.assertEqual(out['checks']['full_best_response']['c5'], 511)
        self.assertEqual(out['checks']['certification_envelope']['c5'], 1680)
        self.assertEqual(out['checks']['cap_decision']['c5'], 9)


class Gate(unittest.TestCase):
    def test_committed_evidence_passes(self):
        g = gates.g_work()
        self.assertEqual(g['status'], 'pass', g['evidence'])

    def test_failing_incomplete_or_stale_evidence_fails(self):
        good = json.loads(audit.EVIDENCE.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'work-audit.json'
            self.assertEqual(gates.g_work(path)['status'], 'fail')                       # no evidence
            for change in ('status', 'case', 'fingerprint'):
                data = copy.deepcopy(good)
                if change == 'status':
                    data['status'] = 'fail'
                elif change == 'case':
                    del data['cases']['lp3-round']
                else:
                    data['provenance']['mapping_fingerprint'] = '0'*64
                path.write_text(json.dumps(data))
                self.assertEqual(gates.g_work(path)['status'], 'fail', change)
            path.write_text(json.dumps(good))
            self.assertEqual(gates.g_work(path)['status'], 'pass')


if __name__ == '__main__':
    unittest.main()
