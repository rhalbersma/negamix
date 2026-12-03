# SPDX-License-Identifier: BSL-1.0
"""S9a reference tests: sequence form, LP oracles, C5 reproduction gate, transaction contract.

Run from training/:  OPENBLAS_NUM_THREADS=1 nice -n 19 python -m unittest test_s9_reference
"""

import unittest

import numpy as np

import s9_augmented_lp as A
import s9_blueprints as B
import s9_lp
from four_quadrant_cfr import materialized
from generic_neural_tree import best_responses
from s9_sequence import SequenceForm

EXACT = 1e-12
GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13')
_SF = {}


def sf_of(name):
    if name not in _SF:
        _SF[name] = SequenceForm(materialized(name))
    return _SF[name]


def random_policy(sf, rng, zero=0.):
    pol = sf.uniform_policy()
    for i in range(sf.n_info):
        v = rng.dirichlet(np.ones(sf.counts[i]))
        if zero and rng.random() < zero:
            v = np.eye(sf.counts[i])[rng.integers(sf.counts[i])]
        pol[i, :sf.counts[i]] = v
    return pol


class SequenceFormTest(unittest.TestCase):
    def test_br_agrees_with_repo(self):
        rng = np.random.default_rng(7)
        for name in GAMES:
            sf = sf_of(name)
            for trial in range(25):
                pol = random_policy(sf, rng, zero=.3 if trial % 2 else 0.)
                ours = np.array(sf.policy_brs(pol))
                np.testing.assert_allclose(ours, best_responses(pol, sf.tree.data), atol=EXACT, rtol=0)

    def test_uniform_sanity(self):
        for name, ref in (('kuhn', 0.458333), ('kuhn13', 0.413462)):     # NashConv / 2 of uniform play
            sf = sf_of(name)
            self.assertAlmostEqual(sf.policy_nashconv(sf.uniform_policy()) / 2, ref, delta=5e-7)

    def test_realization_behaviour_roundtrip(self):
        rng = np.random.default_rng(3)
        for name in GAMES:
            sf = sf_of(name)
            for _ in range(10):
                pol = random_policy(sf, rng, zero=.4)
                for p in (0, 1):
                    r = sf.realization(p, pol)
                    self.assertTrue(sf.check_realization(p, r))
                    back = sf.behaviour(p, r, fallback=pol)
                    np.testing.assert_allclose(sf.realization(p, back), r, atol=EXACT, rtol=0)
                    # where the parent reach is positive the behaviour is recovered exactly
                    for k, i in enumerate(sf.isets[p]):
                        if r[sf.parent_seq[p][k]] > 0:
                            np.testing.assert_allclose(back[i], pol[i], atol=1e-12, rtol=0)

    def test_best_response_q_is_consistent(self):
        rng = np.random.default_rng(5)
        sf = sf_of('kuhn13')
        pol = random_policy(sf, rng)
        for p in (0, 1):
            br = sf.best_response(p, sf.realization(1 - p, pol))
            r_br = sf.realization(p, br.policy)
            # the pure BR attains the value; q at the empty sequence is the value
            self.assertAlmostEqual(r_br @ sf.payoff_vec(p, sf.realization(1 - p, pol)), br.value, delta=EXACT)
            self.assertAlmostEqual(br.q[0], br.value, delta=EXACT)


class LPTest(unittest.TestCase):
    def test_minimax_values(self):
        expect = dict(pennies=0., rps=0., perturbed=.5, kuhn=-1/18, kuhn13=None)
        for name in GAMES:
            sf = sf_of(name)
            a, b = s9_lp.minimax(sf, 0), s9_lp.minimax(sf, 1)
            self.assertAlmostEqual(-a.fun, b.fun, delta=1e-9)            # v = -min BR_1 = min BR_0
            if expect[name] is not None:
                self.assertAlmostEqual(b.fun, expect[name], delta=1e-9)
            self.assertLess(sf.nashconv(a.r, b.r), 1e-9)
            self.assertAlmostEqual(sf.br_value(1, a.r), a.fun, delta=1e-9)

    def test_rps_star_equilibrium(self):
        sf = sf_of('perturbed')
        np.testing.assert_allclose(s9_lp.minimax(sf, 0).r[1:], [1/7, 3/7, 3/7], atol=1e-9)

    def test_min_br_fixed_equals_exact_br(self):
        rng = np.random.default_rng(11)
        for name in ('kuhn', 'kuhn13'):
            sf = sf_of(name)
            pol = random_policy(sf, rng)
            for s in (0, 1):
                r = sf.realization(s, pol)
                sol = s9_lp.min_br(sf, s, free=set(), fixed=r)
                self.assertAlmostEqual(sol.fun, sf.br_value(1 - s, r), delta=1e-9)

    def test_resolve_feasible_at_incumbent_and_safe(self):
        rng = np.random.default_rng(2)
        sf = sf_of('kuhn')
        s, o = 1, 0
        masks = [sf.region(lambda p, a=a: len(p) >= 2 and p[1] == (0, a)) for a in (0, 1)]
        for _ in range(5):
            pol = random_policy(sf, rng)
            y = sf.realization(s, pol)
            E = sf.br_value(o, y)
            for m in masks:
                roots = s9_lp.region_roots(sf, s, m, y)
                for rt in roots:          # exact caps: the incumbent satisfies its own caps with equality
                    V = sf.best_response(o, y).V
                    self.assertAlmostEqual(rt.row @ np.r_[y, V], rt.cap, delta=EXACT)
                for mode in ('feasible', 'best', 'maxmargin'):
                    sol = s9_lp.resolve(sf, s, m, y, mode)
                    self.assertLessEqual(sf.br_value(o, sol.r), E + 1e-9)


class RPSStarTest(unittest.TestCase):
    """F52/F53 and c5_proc A on RPS*: equilibrium, single-valued failure, multi-valued repair, augmented LP."""

    def setUp(self):
        self.sf = sf_of('perturbed')
        self.F = s9_lp.Frontier(self.sf, 0, lambda p, i: 'x' if p == 1 else None)

    def test_single_valued_failure_and_repair(self):
        sf, F = self.sf, self.F
        y = s9_lp.minimax(sf, 1)
        x = s9_lp.minimax(sf, 0)
        v = -x.fun
        J = F.types[0]
        eq = sf.behaviour(1, y.r, fallback=sf.behaviour(0, x.r))
        leaves = sf.payoff_vec(0, y.r)[1:]
        self.assertLess(leaves.max() - leaves.min(), 1e-12)                       # constant single-valued leaves
        pure_R = np.r_[1., 1., 0., 0.]
        self.assertAlmostEqual(sf.br_value(1, pure_R) + v, .5, delta=EXACT)          # pure-R vertex: 0.5
        cols = []
        for k in range(3):
            c = sf.uniform_policy(); c[1, :3] = np.eye(3)[k]; cols.append(F.plan(1, c, J))
        full = F.solve(sf.uniform_policy(), {J: cols}).r
        self.assertLess(sf.br_value(1, full) + v, 1e-9)                            # multi-valued: exact
        _, log, _ = F.generate(sf.uniform_policy(), {J: [F.plan(1, sf.uniform_policy(), J)]})
        expl = [U + v for _, _, _, U in log]
        self.assertEqual(len(log) - 1, 2)                                          # two additions
        np.testing.assert_allclose(expl, [1/6, 0.17857142857142855, 0.], atol=1e-9)  # 0.167 -> 0.179 -> 0

    def test_blueprint_and_augmented_lp(self):
        sf, F = self.sf, self.F
        bp = B.profile(sf, .3, 100)
        self.assertAlmostEqual(A.exact_E(sf, 0, bp), -0.4440, delta=5e-5)           # c5_proc A: E_bp -0.4440
        for W, target in ((A.single_witnesses(F, bp), -0.5352), (A.complete_witnesses(F, bp), -0.5)):
            sol = A.augmented_lp(sf, F, {}, W)
            self.assertAlmostEqual(sol.V_R, target, delta=5e-5)
            self.assertAlmostEqual(sol.V_R, sol.V_R_dual, delta=1e-9)
            lp = F.solve(bp, {J: [F.plan(1, p, J) for p in W[J]] for J in F.types}).fun
            self.assertAlmostEqual(sol.V_R, lp, delta=1e-9)                        # = restricted-frontier LP
            x, _ = A.deploy_solution(sol, {}, bp)
            led = A.ledger(A.exact_E(sf, 0, x), A.exact_E(sf, 0, x), A.restricted_R(sol.aug, sol.x), sol.V_R,
                           -.5, -.5)
            self.assertLess(abs(led['closure']), 1e-12)


if __name__ == '__main__':
    unittest.main()
