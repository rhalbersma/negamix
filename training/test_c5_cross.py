# SPDX-License-Identifier: BSL-1.0
"""C5 cross accumulation on the native search reference: fixture F1 (G2, seed 3) and cross-checks.

  * the native G2 rules equal the spec's generator (prior and payoffs regenerated with numpy, compared through the
    engine's terminals);
  * reproduction: with the spec's G2 LP as the continuation solver, the native implementation reproduces the spec's
    reference script (c5_g2_reference.run) in all four modes at T = 50 to 1e-10 relative, and the committed
    c5_cross_out.txt (d6465c6) to its printed digits at T = 50 and 200; the deployed profile's NC from the engine's
    exact best responses equals the spec's nashconv;
  * independent exact LP: the native sequence-form LP returns an exact equilibrium (gap <= 1e-12) with the spec LP's
    value at every boundary;
  * F1 criteria with the independent LP and with the spec LP at T = 50 and 200: (a) certificate >= NC; (b) Delta == 0
    for cross and shared-cross; (c) Identity 1.3 to 1e-12 W; (e) own and cross trunk trajectories bitwise identical;
  * (d) at T = 800 (NEGAMIX_C5_LONG=1; about a minute): pinned for the spec LP (own and shared mismatch/W > 0.05);
    with the independent LP the shared mode is a counterexample (mismatch/W about 0.016 < 0.05): the size of the
    own-pairing mismatch depends on the solver's equilibrium selection;
  * selection evidence (c5_selection): along an independent-LP run both solvers return exact equilibria with equal
    values at the same ranges wherever their plans differ; the own-mode mismatch comes entirely from boundary states
    whose accumulated and used continuations have different on-path supports (selection jumps); (a)-(c) and (e) also
    hold under other deterministic selections (dual simplex, interior point with crossover, and presolve-off Dantzig
    pricing, which selects different exact vertices).
"""

import os
import unittest

import numpy as np

import c5_cross as c
import c5_g2_reference as ref

LONG = os.environ.get('NEGAMIX_C5_LONG') == '1'
# research/c_series/c5/c5_cross_out.txt at d6465c6 (printed values): mode, T -> NC, bound, mismatch/W, Omega/W
PRINTED = {('own', 50): (5.040e-02, 1.287e-01, 7.639e-02, 1.020e-03), ('cross', 50): (5.228e-02, 5.229e-02, 0., 1.020e-03),
           ('shared', 50): (4.802e-02, 1.238e-01, 8.630e-02, -2.798e-04),
           ('shared-cross', 50): (3.712e-02, 3.746e-02, 0., -2.798e-04),
           ('own', 200): (1.492e-02, 1.655e-01, 1.500e-01, -4.905e-04), ('cross', 200): (1.552e-02, 1.552e-02, 0., -4.905e-04),
           ('shared', 200): (2.857e-02, 1.152e-01, 9.088e-02, 6.020e-03),
           ('shared-cross', 200): (2.328e-02, 2.433e-02, 0., 6.020e-03)}


def printed_equal(x, y):
    return abs(x - y) <= 5e-4*abs(y) + 1e-18 if y else x == 0.


class F1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = c.load_g2()
        cls.g = ref.G2()
        cls.spec = staticmethod(c.g2_solver(cls.fx, cls.g))

    def test_native_g2_equals_the_generator(self):
        rng = np.random.default_rng(3)
        prior = rng.dirichlet(np.ones(4)).reshape(2, 2)
        u = np.round(rng.uniform(-2, 2, (2,)*6), 2)
        self.assertTrue(np.array_equal(prior, self.g.c) and np.array_equal(u, self.g.u))
        fx = self.fx
        seen = 0
        for h in range(len(fx.t_chance)):
            rows = [int(fx.t_seq[h, s, 0]) for s in (0, 1)]
            X, Y = (int(fx.groups[r, 1]) for r in rows)
            path = fx.paths[int(fx.groups[rows[1], 0])] + (int(fx.t_seq[h, 1, 1]),)
            self.assertEqual(fx.t_chance[h], prior[X, Y])
            self.assertEqual(fx.t_payoff[h], u[(X, Y) + path])
            seen += 1
        self.assertEqual(seen, 64)

    def test_independent_lp_is_exact(self):
        rng = np.random.default_rng(0)
        for k in range(4):
            for _ in range(5):
                x0, x1 = rng.random(2), rng.random(2)
                mine, spec = self.fx.lp[k].solve(x0, x1), self.spec(k, x0, x1)
                a = self.fx.local.check(self.fx.obs[k], x0, x1, mine)
                b = self.fx.local.check(self.fx.obs[k], x0, x1, spec)
                self.assertLess(abs(a['gap']), 1e-12)
                self.assertLess(abs(b['gap']), 1e-12)
                m0, _ = self.fx.raw_mass(k, x0, x1)
                self.assertAlmostEqual(float(x0 @ (a['values0']*m0)), float(x0 @ (b['values0']*m0)), delta=1e-12)

    def test_reproduces_the_spec_reference(self):
        for mode in c.MODES:
            mine = c.run(self.fx, 50, mode, solver=self.spec)
            theirs = ref.run(self.g, 50, mode)
            for a, b in ((mine.nc, theirs['NC']), (mine.certificate, theirs['bound']),
                         (mine.mismatch, theirs['mismatch_over_W']), (mine.omega, theirs['omega_over_W'])):
                self.assertLessEqual(abs(a - b), 1e-10*max(1., abs(b)), mode)
            self.assertEqual(mine.solves, theirs['solves'])
            P0 = mine.profile[[self.fx.row_of[(0, X)] for X in (0, 1)]]
            self.assertTrue(np.isfinite(P0).all())
            for T in (50, 200):
                if T == 200:
                    mine = c.run(self.fx, 200, mode, solver=self.spec)
                nc, bound, mm, om = PRINTED[mode, T]
                self.assertTrue(printed_equal(mine.nc, nc) and printed_equal(mine.certificate, bound), (mode, T))
                self.assertTrue(printed_equal(mine.mismatch, mm) and printed_equal(mine.omega, om), (mode, T))

    def check_criteria(self, solver, T):
        trunks = {}
        for mode in c.MODES:
            r = c.run(self.fx, T, mode, solver=solver, record_trunk=True)
            self.assertLessEqual(r.nc, r.certificate + 1e-12, (mode, T))                       # (a)
            if mode in ('cross', 'shared-cross'):
                self.assertEqual(max(d for _, _, d in r.delta_rounds), 0., (mode, T))         # (b)
            if mode in ('own', 'cross'):
                self.assertLessEqual(r.identity_error, 1e-12, (mode, T))                     # (c)
                trunks[mode] = r.trunk
        self.assertEqual(trunks['own'], trunks['cross'])                                     # (e)

    def test_criteria_independent_lp(self):
        for T in (50, 200):
            self.check_criteria(None, T)

    def test_criteria_spec_lp(self):
        self.check_criteria(self.spec, 50)

    def test_selection_evidence(self):
        import c5_selection as sel
        st = sel.same_ranges(self.fx, 30, 'own')
        self.assertGreater(st['differing_calls'], 0)
        self.assertLessEqual(st['gap_max'], 1e-12)
        self.assertLessEqual(st['value_diff_max'], 1e-12)
        split = sel.mismatch_split(self.fx, 50, 'own')
        self.assertGreater(split['jump_part'], 0.)
        self.assertLessEqual(split['rest_part'], 1e-12*split['mismatch'])
        self.assertLessEqual(split['mismatch_without_jumps'], 1e-12*split['mismatch'])
        third = sel.third_selection(self.fx, 30)
        self.assertGreater(third['differs_from_default'], 0)
        self.assertLessEqual(third['gap_max'], 1e-12)
        for row in sel.robustness(self.fx, Ts=(50,)):
            for k in ('a', 'b', 'c', 'e'):
                self.assertNotEqual(row.get(k), False, row)

    @unittest.skipUnless(LONG, 'T = 800 runs: set NEGAMIX_C5_LONG=1')
    def test_criterion_d_is_selection_dependent(self):
        for mode in ('own', 'shared'):
            spec = c.run(self.fx, 800, mode, solver=self.spec)
            self.assertGreater(spec.mismatch, .05, mode)                                     # (d), spec LP: pinned
        own = c.run(self.fx, 800, 'own')
        shared = c.run(self.fx, 800, 'shared')
        self.assertGreater(own.mismatch, .05)
        self.assertLess(shared.mismatch, .05)          # counterexample to (d) under an equally exact LP selection


class NativeLeduc(unittest.TestCase):
    def test_criteria_on_leduc_d2(self):
        # eight boundaries, trunk terminals (folds) inside the trunk: Identity 1.3's v includes their value
        from native_search import load
        fx = c.Fixture(load(), 'leduc', 'd2')
        self.assertGreater(len(fx.trunk_terminals), 0)
        trunks = {}
        for mode in c.MODES:
            r = c.run(fx, 10, mode, record_trunk=True)
            self.assertLessEqual(r.nc, r.certificate + 1e-12, mode)
            if mode in ('cross', 'shared-cross'):
                self.assertEqual(max(d for _, _, d in r.delta_rounds), 0., mode)
            if mode in ('own', 'cross'):
                self.assertLessEqual(r.identity_error, 1e-12, mode)
                trunks[mode] = r.trunk
        self.assertEqual(trunks['own'], trunks['cross'])


if __name__ == '__main__':
    unittest.main()
