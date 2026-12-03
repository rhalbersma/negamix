# SPDX-License-Identifier: BSL-1.0
"""C5 caps (docs/c5-caps-native.md): the exact oracle, the envelope, and fixtures F2/F3 against the reference output
(results/c5-caps/reference/c5_caps_out.txt, a verbatim copy from research/c-series d6465c6). Seconds."""

import itertools
from pathlib import Path
import re
import unittest

import numpy as np

from c5_caps_native import (NestedCaps, SGame, best_response, envelope, envelope_lp, f2, f3, f3_certify, pubs,
                            reach)

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = (ROOT/'results'/'c5-caps'/'reference'/'c5_caps_out.txt').read_text()


def ref(pattern, cast=float):
    m = re.search(pattern, REFERENCE)
    assert m, pattern
    return [cast(x) for x in m.groups()]


def brute_force_br(game, sig, w_root):
    """Exploiter best response by enumerating its pure strategies (one action per public exploiter node)."""
    infosets = [p for n in range(1, game.L, 2) for p in pubs(n)]
    best = -np.inf
    for choice in itertools.product((0, 1), repeat=len(infosets)):
        act = dict(zip(infosets, choice))
        total = 0.
        for leaf in pubs(game.L):
            if all(act[leaf[:i]] == leaf[i] for i in range(1, game.L, 2)):
                total += float(reach(game, sig, leaf, w_root) @ -game.u[leaf])
        best = max(best, total)
    return best


class Oracle(unittest.TestCase):
    def test_max_sum_equals_brute_force_over_exploiter_strategies(self):
        for seed in (0, 7):
            g = SGame(streets=2, seed=seed)
            rng = np.random.default_rng(seed)
            for w in (g.c, rng.uniform(0, 1, 2), np.array([1., 0.]), np.array([0., 1e-300])):
                self.assertAlmostEqual(best_response(g, g.sig, (), w)[0], brute_force_br(g, g.sig, w), delta=1e-12)

    def test_envelope_closed_form_equals_the_lp_and_bounds_the_exact_value(self):
        g = SGame()
        caps = f3_certify(g)
        rng = np.random.default_rng(3)
        for p in pubs(4):
            c = caps.caps[p]
            points = [(np.eye(2)[X], c['kappa'][X]) for X in (0, 1)] + [(c['w0'], c['v0'])]
            for _ in range(10):
                w = rng.uniform(0, 1, 2)
                closed = envelope(c['kappa'], c['w0'], c['v0'], w)[0]
                self.assertAlmostEqual(closed, envelope_lp(points, w), delta=1e-9)
                self.assertGreaterEqual(closed, best_response(g, g.sig, p, w)[0] - 1e-12)
            self.assertAlmostEqual(envelope(c['kappa'], c['w0'], c['v0'], 3*c['w0'])[0], 3*c['v0'], delta=1e-12)


class F2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, *_ = f2(SGame())

    def test_against_the_reference_output(self):
        o = self.out
        self.assertAlmostEqual(o['V'], ref(r'exploiter BR value V = ([\d.]+)')[0], delta=5e-6)
        margins = [float(x) for x in re.search(r'margins \(sorted\): ([\d. ]+)\n', REFERENCE).group(1).split()]
        self.assertEqual([round(m, 3) for m in o['margins']], margins)
        self.assertLessEqual(o['prop22']['increase_max_error'], 1e-12)                       # (a)
        self.assertEqual(o['prop22']['decrease_outside_bracket'], 0)
        self.assertEqual([tuple(r) for r in o['superadditive']['regions']], [(1, 1, 0, 0), (1, 1, 1, 1)])   # (b)
        self.assertEqual(o['superadditive']['alone'], [0., 0.])
        self.assertAlmostEqual(o['superadditive']['joint'], ref(r'jointly dV = ([\d.]+)')[0], delta=5e-5)
        self.assertLessEqual(o['thm24_max_excess'], 1e-12)                                     # (c)
        self.assertLessEqual(o['drift']['max_ratio'], 1.)                                       # (d)
        self.assertAlmostEqual(o['drift']['max_ratio'], ref(r'= ([\d.]+) \(<= 1\)')[0], delta=5e-4)
        self.assertEqual(o['drift']['halved'], ref(r'\(<= 1\); (\d+) \(trial', int)[0])
        self.assertEqual([o['visits']['trunk'], o['visits']['full']],
                         ref(r'one trunk pass \((\d+) public nodes.*traversal = (\d+) public', int))


class F3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = f3(SGame())

    def test_against_the_reference_output(self):
        o = self.out
        self.assertEqual(o['certification']['visits'], ref(r'(\d+) node visits', int)[0])
        lo, hi = ref(r'over random reaches in \[([-\d.e]+), ([\d.]+)\]')
        self.assertGreaterEqual(o['r2_soundness'][0], -1e-12)
        self.assertAlmostEqual(o['r2_soundness'][0], lo, delta=1e-16)
        self.assertAlmostEqual(o['r2_soundness'][1], hi, delta=5e-4)
        blocks = re.findall(r'accept\s+(\d+).*?\n\s+reject-unsafe\s+(\d+).*?\n\s+reject-conservative\s+(\d+)', REFERENCE)
        self.assertEqual(len(blocks), 2)
        for label, (a, u, c) in zip(('per-type', 'envelope'), blocks):
            r = o[label]
            self.assertEqual([r['accept'], r['reject_unsafe'], r['reject_conservative']], [int(a), int(u), int(c)], label)
            self.assertEqual(r['soundness_violations'], 0)                                       # (a)
            self.assertEqual(r['unsafe_accepted'], 0)                                            # (b)
            self.assertGreaterEqual(r['min_cap_minus_true'], 0.)
            self.assertEqual(r['visits_per_decision'], 9.)                                       # (c)
            self.assertEqual(r['full_visits_per_decision'], 511.)
        self.assertGreater(o['envelope']['accept'], o['per-type']['accept'])                     # (d)

    def test_no_certified_descendant_is_visited(self):
        g = SGame()
        caps = f3_certify(g)
        keep = NestedCaps(g)
        keep.caps = {p: c for p, c in caps.caps.items() if len(p) == 4 and p[:2] == (0, 1)}
        sig2 = dict(g.sig)
        sig2[(0, 1)] = np.array([.2, .7])
        stop, leaf = keep.stop_leaf(sig2)
        _, visits, values = best_response(g, sig2, (0, 1), reach(g, sig2, (0, 1)), leaf, stop)
        self.assertEqual(max(len(q) for q in values), 4)          # stops at the R2 roots: no R2/R3 interior node
        self.assertEqual(visits, 7)


class Measurements(unittest.TestCase):
    def test_storage_visits_and_amortization_accounting(self):
        from c5_caps_measure import measure
        m = measure(SGame(), n=40)
        self.assertEqual(m['certificate envelope']['bytes'], 80*40)            # kappa (2) + w0 (2) + V(w0), float64
        self.assertEqual(m['certificate per-type']['bytes'], 80*16)
        self.assertEqual(m['certificate envelope']['construction_visits'], 1680)
        self.assertEqual(m['certificate per-type']['construction_visits'], 1120)
        d, full = m['decision envelope'], m['full traversal']
        self.assertEqual((d['visits_per_decision'], full['visits_per_decision']), (9., 511.))
        self.assertEqual(d['avoided_visits_per_decision'], 502.)
        self.assertAlmostEqual(m['amortization']['decisions_to_break_even'], 1680/502)
        self.assertLess(m['cap evaluation']['closed_form_seconds'], m['cap evaluation']['lp_seconds'])


if __name__ == '__main__':
    unittest.main()
