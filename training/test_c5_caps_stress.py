# SPDX-License-Identifier: BSL-1.0
"""Stress tests of the C5 caps (training/c5_caps_stress.py), reduced sizes, seeds 7 and 11. Every acceptance is
checked against the exhaustive exact oracle inside the stress functions; here the guarded procedures must have no
unsafe acceptance and no soundness violation, every stale certificate must be refused, and the unguarded shortcuts
(validity conditions violated on purpose) must be shown to fail, so that the guards are known to matter."""

import unittest

from c5_caps_native import SGame
from c5_caps_stress import st1, st2, st3, st4, st5

SEEDS = (7, 11)


def clean(r):
    return r['unsafe_accepted'] == 0 and r.get('soundness_violations', 0) == 0


class Stress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = {s: SGame(seed=s) for s in SEEDS}

    def test_st1_changing_upstream_ranges(self):
        for s, g in self.games.items():
            r = st1(g, n=120)
            self.assertTrue(clean(r['guarded']) and clean(r['guarded_exact_siblings']), s)
            self.assertGreater(r['siblings_recomputed'], 0)
            self.assertLess(r['guarded']['visits_per_decision'], r['guarded']['full_visits_per_decision'])
            self.assertGreater(r['unguarded_stale_siblings']['soundness_violations'], 0)     # the condition matters
            self.assertGreater(r['degree1_caps']['soundness_violations'], 0)                 # degree-1 caps fail

    def test_st2_zero_tiny_and_subnormal_reach(self):
        for s, g in self.games.items():
            r = st2(g, n=80)
            self.assertGreater(r['zero']['zero_w0_entries'], 0)
            self.assertGreater(r['subnormal']['subnormal_w0_entries'], 0)
            for label, x in r.items():
                self.assertTrue(clean(x['decisions']), (s, label))
                self.assertEqual(x['cap_evaluations']['violations'], 0, (s, label))

    def test_st3_interacting_regions(self):
        for s, g in self.games.items():
            r = st3(g, n=100)
            self.assertTrue(clean(r['joint_incremental']), s)
            self.assertEqual(r['allocated_slacks']['unsafe_accepted'], 0, s)
            self.assertGreater(r['per_region_unsafe_count'], 0, s)                      # Prop 2.3: super-additive
            for e in r['per_region_unsafe_examples']:
                self.assertTrue(all(d <= m for d, m in zip(e['deltas'], e['margins'])))
                self.assertGreater(e['joint_dV'], .002)

    def test_st4_nested_replacement(self):
        for s, g in self.games.items():
            r = st4(g, n=120)
            for label, x in r.items():
                self.assertEqual(x['refused_stale'], 120, (s, label))                   # every stale cap refused
                self.assertTrue(clean(x['guarded']), (s, label))
                self.assertGreater(x['unguarded_stale_caps']['soundness_violations'], 0, (s, label))

    def test_st5_repeated_reuse(self):
        for s, g in self.games.items():
            r = st5(g, steps=120)
            self.assertTrue(clean(r['walk']), s)
            self.assertEqual(r['caps_recertified'], 0)
            self.assertEqual(r['margins_with_drift']['unsafe'], 0, s)
            self.assertGreater(r['margins_with_drift']['accept'], 0, s)
            self.assertGreater(r['margins_stale_unsound']['unsafe'], 0, s)


if __name__ == '__main__':
    unittest.main()
