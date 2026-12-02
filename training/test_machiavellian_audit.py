# SPDX-License-Identifier: BSL-1.0
"""Tests of the Machiavellian audit (training/machiavellian_audit.py). BSL-1.0.

Run from training/ with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m unittest test_machiavellian_audit` (the native
module must be built; NEGAMIX_CPP_BUILD may point to its build directory).
"""

from functools import lru_cache
import unittest

import numpy as np

from machiavellian_audit import Audit, CONFIGS, MixedMmd
from mmd import Mmd, cfr_run, random_policy


@lru_cache(maxsize=None)
def audit(name):
    return Audit(name)


@lru_cache(maxsize=None)
def equilibrium(name):
    a = audit(name)
    state, _ = cfr_run(a.g, 'pdcfr+', 3000)
    return state[0].copy()


def broken_kuhn():
    """Kuhn equilibrium with seat 1's response to a bet (public state 2) replaced by 'always fold': the deterrent
    against seat 0's bluffs is removed."""
    a = audit('kuhn')
    p = equilibrium('kuhn').copy()
    for i, (o, _) in enumerate(a.g.groups):
        if o == 2:
            p[i] = 0.
            p[i, 0] = 1.
    return p


class Detector(unittest.TestCase):
    def test_broken_deterrent_is_found(self):
        a = audit('kuhn')
        eq, p = equilibrium('kuhn'), broken_kuhn()
        d2 = a.d2(p)
        f, r = a.d1(p)
        self.assertEqual(int(np.nanargmax(d2)), 2)
        self.assertEqual(int(np.argmax(f)), 2)
        self.assertEqual(int(np.argmax(r)), 2)
        # hand-checked: restoring the equilibrium rows at state 2 is optimal, so the local minimax reduction equals the
        # exploiter's whole excess over the game value, 1.0556 - (-0.0556) = 10/9 in Kuhn units
        excess = a.br_values(p)[0] - a.br_values(eq)[0]
        self.assertAlmostEqual(d2[2], excess, places=10)
        self.assertAlmostEqual(d2[2], 10/9, places=10)

    def test_zero_at_exact_equilibrium(self):
        for name in ('kuhn', 'perturbed'):
            a = audit(name)
            eq = equilibrium(name)
            self.assertLess(a.exploit(eq), 1e-14)
            d2 = a.d2(eq)
            self.assertLess(np.nanmax(np.abs(d2)), 1e-10)
            for sub in (True,):
                self.assertLess(np.nanmax(np.abs(a.d2(eq, subtree=sub))), 1e-10)

    def test_fixed_exploiter_score_is_not_zero_at_equilibrium(self):
        """D1 holds one pure best response fixed; at an equilibrium the defender can exploit that pure response, so
        D1 > 0 there (documented limitation; RPS: uniform equilibrium, the tie-broken best response is pure)."""
        a = audit('rps')
        eq = equilibrium('rps')
        f, _ = a.d1(eq)
        self.assertGreater(f.max(), .1)
        self.assertLess(np.nanmax(np.abs(a.d2(eq))), 1e-12)


class Repair(unittest.TestCase):
    def test_lp_value_is_attained(self):
        a = audit('leduc')
        p = random_policy(a.g.counts, a.g.width, 3)
        for o in (2, 20, 53):
            r = int(a.an.b.seat[o])
            for rows in (a.an.rows_at[o], [i for i in a.an.rows(a.an.subtree(o)) if a.g.seats[i] == r]):
                val, rep, _ = a.minimax(p, rows)
                self.assertAlmostEqual(a.br_values(rep)[1 - r], val, places=9)
                self.assertLessEqual(val, a.br_values(p)[1 - r] + 1e-12)
                untouched = np.setdiff1d(np.arange(a.g.rows), rows)
                np.testing.assert_array_equal(rep[untouched], p[untouched])

    def test_restricted_minimax_against_brute_force(self):
        """One free two-action row (1-D) and two free rows (2-D): BR_d is convex in the free probabilities, so nested
        ternary search is an exact brute-force reference."""
        a = audit('kuhn')
        p = random_policy(a.g.counts, a.g.width, 7)
        rows2 = [i for i, (o, _) in enumerate(a.g.groups) if o == 2]

        def value(free, probs):
            q = p.copy()
            for i, x in zip(free, probs):
                q[i, 0], q[i, 1] = x, 1. - x
            return a.br_values(q)[0]

        def ternary(f, lo=0., hi=1., n=200):
            for _ in range(n):
                m1, m2 = lo + (hi - lo)/3, hi - (hi - lo)/3
                if f(m1) <= f(m2):
                    hi = m2
                else:
                    lo = m1
            return f((lo + hi)/2)

        for free in ([rows2[0]], rows2[:2]):
            if len(free) == 1:
                brute = ternary(lambda x: value(free, [x]))
            else:
                brute = ternary(lambda x: ternary(lambda y: value(free, [x, y]), n=100), n=100)
            lp, _, _ = a.minimax(p, free)
            cur, trace, _ = a.double_oracle(p, free)
            self.assertAlmostEqual(lp, brute, places=8)
            self.assertAlmostEqual(a.br_values(cur)[0], lp, places=9)
            self.assertTrue(trace[-1].get('converged', False))


class MixedFeedback(unittest.TestCase):
    def test_python_step_matches_native_mmd(self):
        a = audit('leduc')
        for name in ('dil-ent', 'dil-euc'):
            cfg = CONFIGS[name]
            native = Mmd(a.g, cfg, init=random_policy(a.g.counts, a.g.width, 1))
            native.advance(300)
            state = dict(policy=native.policy, log_policy=native.log_policy, magnet=native.magnet,
                         average=native.average, t=native.t)
            m = MixedMmd(a, cfg, state, lam=0.)
            native.advance(200)
            for _ in range(200):
                m.step()
            np.testing.assert_allclose(m.policy, native.policy, atol=1e-10)
            np.testing.assert_allclose(m.magnet, native.magnet, atol=1e-10)

    def test_mixed_gradient_is_gradient_against_mixture(self):
        """The sequence-form gradient is linear in the opponent realization plan: the behavioural mixture's gradient
        equals 0.99 g(sigma) + 0.01 g(BR)."""
        a = audit('leduc')
        p = random_policy(a.g.counts, a.g.width, 5)
        m = MixedMmd(a, CONFIGS['dil-ent'], dict(policy=p, log_policy=np.log(np.where(a.g.legal, p, 1.)),
                                                 magnet=p, average=0*p, t=0), lam=.01)
        brs = {d: a.best_response(p, d)[0] for d in (0, 1)}
        for seat in (0, 1):
            mix = m.mixed_opponent(p, brs, seat)
            g_mix, _ = a.g.native.sequence_values(mix)
            g_p, _ = a.g.native.sequence_values(p)
            q = p.copy()
            q[a.rows_of[1 - seat]] = brs[1 - seat][a.rows_of[1 - seat]]
            g_b, _ = a.g.native.sequence_values(q)
            rows = a.rows_of[seat]
            np.testing.assert_allclose(g_mix[rows], .99*g_p[rows] + .01*g_b[rows], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
