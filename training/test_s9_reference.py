# SPDX-License-Identifier: BSL-1.0
"""S9a reference tests: sequence form, LP oracles, C5 reproduction gate, transaction contract.

Run from training/:  OPENBLAS_NUM_THREADS=1 nice -n 19 python -m unittest test_s9_reference
"""

import unittest

import numpy as np

import native_provider
import s9_lp
from four_quadrant_cfr import materialized
from generic_neural_tree import best_responses
from s9_sequence import SequenceForm

EXACT = 1e-12
GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13')
NATIVE = ('kuhn', 'kuhn13')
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
    def test_br_agrees_with_repo_and_native(self):
        rng = np.random.default_rng(7)
        module = native_provider.load_module()
        for name in GAMES:
            sf = sf_of(name)
            if name in NATIVE:
                info = module.game_info(name)
                m = sf.native_map(info)
            for trial in range(25):
                pol = random_policy(sf, rng, zero=.3 if trial % 2 else 0.)
                ours = np.array(sf.policy_brs(pol))
                np.testing.assert_allclose(ours, best_responses(pol, sf.tree.data), atol=EXACT, rtol=0)
                if name in NATIVE:
                    nat = sf.to_native(pol, m, int(info['width']))
                    np.testing.assert_allclose(ours, module.best_responses(name, nat), atol=EXACT, rtol=0)
                    self.assertAlmostEqual(ours.sum() / 2, module.exploit(name, nat), delta=EXACT)
                    np.testing.assert_array_equal(sf.from_native(nat, m), pol)

    def test_uniform_native_sanity(self):
        module = native_provider.load_module()
        for name, ref in (('kuhn', 0.458333), ('kuhn13', 0.413462)):
            sf = sf_of(name)
            self.assertAlmostEqual(sf.policy_nashconv(sf.uniform_policy()) / 2, ref, delta=5e-7)
            info = module.game_info(name)
            m = sf.native_map(info)
            self.assertEqual(sorted(m.tolist()), list(range(sf.n_info)))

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


if __name__ == '__main__':
    unittest.main()
