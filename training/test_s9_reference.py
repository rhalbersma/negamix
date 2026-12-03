# SPDX-License-Identifier: BSL-1.0
"""S9a reference tests: sequence form, LP oracles, C5 reproduction gate, transaction contract.

Run from training/:  OPENBLAS_NUM_THREADS=1 nice -n 19 python -m unittest test_s9_reference
"""

import unittest

import numpy as np

import s9_augmented_lp as A
import s9_blueprints as B
import s9_lp
import s9a_reproduce as R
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


class C5VectorMapTest(unittest.TestCase):
    """C5's equilibrium realization vectors (results/s9/s9a/c5-equilibrium/c5_equilibrium.json), read as data."""

    def test_map_structure_constraints_and_value(self):
        for name in ('kuhn', 'kuhn13', 'perturbed'):
            sf = sf_of(name)
            maps = B.c5_map(name, sf)                     # seats, counts, parent sequences asserted inside
            r = B.c5_equilibrium_realization(name, sf)    # constraints (1e-12) and value_p0 asserted inside
            for p in (0, 1):
                self.assertTrue(sf.check_realization(p, r[p], EXACT))
                self.assertEqual(sorted(maps[p][0]), sorted(sf.isets[p]))
            self.assertAlmostEqual(sf.value(*r), B.c5_data()['games'][name]['value_p0'], delta=EXACT)
            self.assertEqual(B.c5_game_name(sf), name)
            pol = B.c5_equilibrium_profile(name, sf)
            self.assertLessEqual(sf.policy_nashconv(pol), EXACT)

    def test_kuhn_key_mapping(self):
        sf = sf_of('kuhn')
        rows, _ = B.c5_map('kuhn', sf)[0]
        keys = [tuple(I['key']) for I in B.c5_data()['games']['kuhn']['players'][0]['infosets']]
        for (p, card, hist), i in zip(keys, rows):
            self.assertEqual((int(sf.groups[i, 0]), int(sf.groups[i, 1])), (B.KUHN_OBS[hist], card))

    def test_profile_eq_selector(self):
        sf = sf_of('kuhn')
        a = B.profile(sf, .3, 100, 'c5', 'kuhn')
        b = B.profile(sf, .3, 100, B.c5_equilibrium_profile('kuhn', sf))
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(B.profile(sf, .3, 100), B.profile(sf, .3, 100, 'ours')))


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


class SafeResolveTest(unittest.TestCase):
    """F54-F58 (c5_safe parts 2 and 3)."""

    def test_part2(self):
        p2 = R.part2()
        for key in ('kuhn moderate c+b', 'kuhn strong c+b'):
            for m, (mean, worst) in R.P2_TARGET[key].items():
                self.assertAlmostEqual(p2[key]['dE'][m]['mean'], mean, delta=R.PRINT_TOL, msg=(key, m))
                self.assertAlmostEqual(p2[key]['dE'][m]['worst'], worst, delta=R.PRINT_TOL, msg=(key, m))
        for key, v in p2.items():
            if 'scoring' in key:
                self.assertLess(v['worst'], EXACT)
                continue
            self.assertEqual(v['safe_ok'], v['n'])                                  # F54
            self.assertEqual(v['t_zero'], v['n'])                                   # F56
            self.assertEqual(v['order_joint_ok'], v['n'])                           # F57, regions coordinated
        # finding: per-region "best inside Resolve" (C5's composition) is above Resolve on these instances
        self.assertEqual(p2['kuhn13 moderate c+b']['order_violations'], [0, 1, 5, 6, 7, 8, 9, 11, 13, 15, 17, 18])
        self.assertEqual(p2['kuhn13 strong c+b']['order_violations'], [9])

    def test_part3_gifts(self):
        p3 = R.part3()
        self.assertEqual(p3['violations'], dict(split=0, unsplit=2, joint=0))
        for k, t in (('split', -.0481), ('unsplit', -.0509), ('joint', -.0612)):
            self.assertAlmostEqual(p3['mean_dE'][k], t, delta=R.PRINT_TOL)


def assert_cg_tie_consistent(test, v, target):
    """F60 CG without requiring C5's witness counts: the CG value equals exact, every witness is a rival best response
    at its iteration, and a count may differ from C5's only in a run where the rival best response was tied (counts
    are implementation-dependent under ties)."""
    test.assertLess(v['cg_equals_exact'], 1e-9)
    test.assertLess(v['cg_br_err'], EXACT)
    for c, t, ties in zip(v['cg'], target, v['cg_ties']):
        if tuple(c) != tuple(t):
            test.assertGreater(sum(ties), 0, (c, t))


class KuhnPart4Test(unittest.TestCase):
    """F59-F61 (c5_safe part 4, erratum types): KP3 to print precision; invariants on KP3 and KP13."""

    @classmethod
    def setUpClass(cls):
        cls.p4 = R.part4()

    def test_kp3_matches_c5(self):
        for key in ('kuhn weak', 'kuhn moderate', 'kuhn strong'):
            ncbp, tgt = R.P4_TARGET[key]
            self.assertAlmostEqual(self.p4[key]['NC_bp'], ncbp, delta=R.PRINT_TOL)
            for m, t in tgt.items():
                self.assertAlmostEqual(self.p4[key]['dNC'][m], t, delta=R.PRINT_TOL, msg=(key, m))
            self.assertEqual(self.p4[key]['single_worse'], R.P4_SINGLE_WORSE[key])
            assert_cg_tie_consistent(self, self.p4[key], R.P4_CG[key])

    def test_invariants(self):
        for key, v in self.p4.items():
            if 'scoring' in key:
                self.assertLess(v['worst'], EXACT)                                  # ours = repo BR
                continue
            self.assertEqual(v['never_worse']['exact'], v['n'])                     # F60
            self.assertEqual(v['never_worse']['cg'], v['n'])
            self.assertLess(v['cg_equals_exact'], 1e-9)
            self.assertLess(v['exact_eq_equals_full'], 1e-9)                        # F61
            for r in v['rows']:
                for s in (0, 1):                                                    # own portfolio <= fixed
                    self.assertLessEqual(r['m']['own_portfolio'][s], r['m']['exact'][s] + 1e-9)
            if 'strong' in key:
                self.assertEqual(v['single_worse'], v['n'])                         # F59: 6/6
                self.assertEqual(v['single_face_worse'], v['n'])                    # selection-independent


class ProcTest(unittest.TestCase):
    """c5_proc A, B, E and F68, F70-F73, F78, F79."""

    @classmethod
    def setUpClass(cls):
        cls.a = R.proc_a()

    def test_proc_a_targets_and_cross_checks(self):
        for key, (vr1, vr2, vp, vs, ebp) in R.PROC_A_TARGET.items():
            rec = self.a[key]
            self.assertAlmostEqual(rec['V_star'], vs, delta=R.PRINT_TOL)
            if not key.startswith('KP13'):                                          # KP13: finding F-eq
                self.assertAlmostEqual(rec['E_bp'], ebp, delta=R.PRINT_TOL)
                self.assertAlmostEqual(rec['V_P'], vp, delta=R.PRINT_TOL)
                self.assertAlmostEqual(rec['witnesses']['{bp}']['V_R'], vr1, delta=R.PRINT_TOL)
                self.assertAlmostEqual(rec['witnesses']['complete']['V_R'], vr2, delta=R.PRINT_TOL)
            self.assertAlmostEqual(rec['witnesses']['complete']['V_R'], rec['V_P'], delta=1e-9)
            for w, d in rec['witnesses'].items():
                self.assertAlmostEqual(d['V_R'], d['V_R_direct'], delta=1e-9)
                self.assertAlmostEqual(d['V_R'], d['V_R_dual'], delta=1e-9)
                self.assertAlmostEqual(d['V_R_fixed'], d['V_R_fixed_lp'], delta=1e-9)
                self.assertLess(abs(d['ledger']['closure']), 1e-12)                 # F70
                for t, v in d['ledger']['terms'].items():
                    self.assertGreaterEqual(v, -1e-9, (key, w, t))                  # no sign flip
                self.assertLessEqual(rec['V_P'], rec['E_bp'] + 1e-9)                # exact multi-valued <= bp

    def test_f70_missing_gap(self):
        d = self.a['KP13 s=0 eps=0.03']['witnesses']['{bp}']
        self.assertGreater(d['ledger']['terms']['missing'], .1)
        self.assertGreater(d['missing_face_min'], .1)                               # every optimal point
        self.assertLess(abs(d['ledger']['terms']['optimization']), 1e-9)

    def test_f71_f72_mixtures(self):
        b = R.proc_b()
        self.assertAlmostEqual(b['disjoint support']['rw_value'], .75, delta=EXACT)
        self.assertAlmostEqual(b['disjoint support']['naive_value'], .5, delta=EXACT)
        self.assertAlmostEqual(b['shared support']['rw_value'], .7, delta=EXACT)
        self.assertAlmostEqual(b['shared support']['naive_value'], .5, delta=EXACT)
        for g in ('KP3', 'KP13'):
            self.assertLess(b[f'{g} 20 rivals']['rw_worst'], EXACT)

    def test_f68_f72_f73_structure(self):
        st = R.structure()
        for k, v in st.items():
            if k.startswith('F72'):
                self.assertGreater(v['zero_reach_rows'], 0)
                self.assertLess(v['spread'], EXACT)
                continue
            self.assertTrue(v['rival_keys_exclude_k'])
        self.assertEqual(st['KP3 s=0']['rival_types'], 6)                           # 2 public states x 3 cards
        self.assertEqual(st['KP13 s=0']['rival_types'], 26)

    def test_f78_f79_double_oracle(self):
        e = R.proc_e()
        self.assertAlmostEqual(e['static']['E'], .9, delta=1e-9)
        self.assertAlmostEqual(e['pricing']['E'], 0., delta=1e-9)
        self.assertEqual((e['static']['searcher_plans_added'], e['pricing']['searcher_plans_added']), (1, 2))
        cd = R.proc_cd()
        for v in cd.values():
            self.assertLess(v['pricing']['equals_V_star'], 1e-9)
            self.assertGreaterEqual(v['pricing']['rho_min'], -1e-12)



class EquilibriumVectorTest(unittest.TestCase):
    """F-EQ: our and C5's equilibrium vectors verified independently in the original games."""

    @classmethod
    def setUpClass(cls):
        cls.e = R.equilibria(n_random=20)

    def test_guarantee_and_nashconv(self):
        for g, rec in self.e.items():
            self.assertLess(abs(rec['value_p0'] - rec['value_p0_c5_json']), EXACT)
            for k, v in rec['guarantee'].items():
                self.assertLess(v['err_ours'], EXACT, (g, k))
                self.assertLess(v['err_repo'], EXACT, (g, k))
            for k, v in rec['nashconv'].items():                                    # including mixed pairs
                self.assertLess(v['ours'], EXACT, (g, k))
                self.assertLess(v['repo'], EXACT, (g, k))

    def test_vertices_and_differences(self):
        for g, rec in self.e.items():
            for k, v in rec['vertex'].items():
                self.assertTrue(v['minimax_lp']['basic'], (g, k))
                self.assertTrue(v['extreme_point'], (g, k))
        for g in ('RPS*', 'KP3'):
            for p in ('P0', 'P1'):
                self.assertEqual(self.e[g]['differences'][p]['max_realization_diff'], 0.)
        k13 = self.e['KP13']['differences']
        self.assertEqual(k13['P1']['max_realization_diff'], 0.)
        self.assertEqual(len(k13['P0']['infosets']), 5)
        self.assertGreater(self.e['KP13']['kp13_p0_vertex_sample']['distinct_vertices'], 6)


class VertexRobustnessTest(unittest.TestCase):
    """F-VR and the F-eq resolution: KP13 fixtures under both equilibrium vectors (KP3 as control)."""

    @classmethod
    def setUpClass(cls):
        cls.p4 = {eq: R.part4(eq=eq) for eq in ('ours', 'c5')}
        cls.a = {eq: R.proc_a(eq=eq) for eq in ('ours', 'c5')}
        cls.cd = {eq: R.proc_cd(eq=eq) for eq in ('ours', 'c5')}

    def test_c5_vector_reproduces_feq_rows(self):
        for key in ('kuhn13 moderate', 'kuhn13 strong'):
            ncbp, tgt = R.P4_TARGET[key]
            self.assertAlmostEqual(self.p4['c5'][key]['NC_bp'], ncbp, delta=R.PRINT_TOL)
            for m, t in tgt.items():
                self.assertAlmostEqual(self.p4['c5'][key]['dNC'][m], t, delta=R.PRINT_TOL, msg=(key, m))
        self.assertAlmostEqual(self.p4['c5']['kuhn13 weak']['dNC']['single_eq'], -.6103, delta=R.PRINT_TOL)
        for key in ('KP13 s=0 eps=0.03', 'KP13 s=1 eps=0.3'):
            vr1, vr2, vp, vs, ebp = R.PROC_A_TARGET[key]
            rec = self.a['c5'][key]
            for got, t in ((rec['witnesses']['{bp}']['V_R'], vr1), (rec['witnesses']['complete']['V_R'], vr2),
                           (rec['V_P'], vp), (rec['E_bp'], ebp)):
                self.assertAlmostEqual(got, t, delta=R.PRINT_TOL, msg=key)
        c = self.cd['c5']
        self.assertAlmostEqual(c['KP13 s=0 eps=0.3']['E_bp'], .1302, delta=R.PRINT_TOL)
        self.assertAlmostEqual(c['KP13 s=0 eps=0.03']['fixed_continuation_optimum'], .0679, delta=R.PRINT_TOL)

    def test_f60_cg_counts_tie_dependent(self):
        for eq in ('ours', 'c5'):
            for key in ('kuhn13 weak', 'kuhn13 moderate', 'kuhn13 strong'):
                assert_cg_tie_consistent(self, self.p4[eq][key], R.P4_CG[key])
        v = self.p4['c5']['kuhn13 moderate']
        self.assertEqual(tuple(v['cg'][0]), (3, 32))                                # C5 prints (3, 33)
        self.assertEqual(v['cg_ties'][0], [2, 1, 4])                                # ties per CG iteration

    def test_must_agree(self):
        for qual in ('weak', 'moderate', 'strong'):
            for g in ('kuhn', 'kuhn13'):
                a, b = self.p4['ours'][f'{g} {qual}'], self.p4['c5'][f'{g} {qual}']
                for ra, rb in zip(a['rows'], b['rows']):
                    for m in ('full', 'exact_eq'):
                        np.testing.assert_allclose(ra['m'][m], rb['m'][m], atol=1e-9)
                    self.assertAlmostEqual(ra['bp'][1], rb['bp'][1], delta=1e-12)     # P1 blueprint only
                    for m in ('exact', 'cg', 'own_portfolio'):
                        self.assertAlmostEqual(ra['m'][m][1], rb['m'][m][1], delta=1e-9)
                    if g == 'kuhn':                                                 # control: identical vectors
                        self.assertEqual(ra['m'], rb['m'])
                for v in (a, b):                                                    # invariants under both
                    self.assertEqual(sum(v['never_worse'][m] for m in ('cg', 'exact', 'own_portfolio')), 3 * v['n'])
                    self.assertLess(v['cg_equals_exact'], 1e-9)
                    self.assertLess(v['exact_eq_equals_full'], 1e-9)
        for eq in ('ours', 'c5'):
            for key, rec in self.a[eq].items():
                for d in rec['witnesses'].values():
                    self.assertLess(abs(d['ledger']['closure']), 1e-12)
                    self.assertGreaterEqual(min(d['ledger']['terms'].values()), -1e-9)
            for v in self.cd[eq].values():
                self.assertLess(v['pricing']['equals_V_star'], 1e-9)
        k = 'KP13 s=1 eps=0.3'
        for q in ('E_bp', 'V_P', 'V_star'):
            self.assertAlmostEqual(self.a['ours'][k][q], self.a['c5'][k][q], delta=1e-9)


class F57RegressionTest(unittest.TestCase):
    """Why the trunk is optimized jointly: on the minimal F57 instance (KP13 moderate, both regions, seed 0) C5's
    per-region composition of best-inside-Resolve points is strictly worse than plain Resolve, while the jointly
    optimized best inside Resolve and the joint min-BR are better. A finding about C5's composition, not ours."""

    def test_minimal_instance(self):
        for eq in ('ours', 'c5'):
            d = R.f57_regression(eq)['dE']
            self.assertLessEqual(d['joint'], d['resolve+best_joint'] + 1e-9)
            self.assertLessEqual(d['resolve+best_joint'], d['resolve'] + 1e-9)
            self.assertGreater(d['resolve+best'], d['resolve'] + 1e-3)               # per-region composition worse
            self.assertAlmostEqual(d['resolve'], -0.126801, delta=1e-6)
            self.assertAlmostEqual(d['resolve+best'], -0.122680, delta=1e-6)
            self.assertAlmostEqual(d['resolve+best_joint'], -0.148348, delta=1e-6)
            self.assertAlmostEqual(d['joint'], -0.161159, delta=1e-6)               # joint beats Resolve by 0.034358


if __name__ == '__main__':
    unittest.main()
