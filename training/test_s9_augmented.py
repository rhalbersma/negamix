# SPDX-License-Identifier: BSL-1.0
"""S9b tests: the augmented multi-valued frontier game (s9_augmented) and its invariants F68, F71, F72, F73."""

import unittest

import numpy as np

from s9_augmented import (AugmentedGame, AugmentedRules, BaseGame, Frontier, TreeMap, TypeTree, audit_information,
                          augmented_behaviour, best_response, blueprint, deploy, expected, infosets, kuhn_labels,
                          matrix_labels, mixture_value, naive_average, normalized, reconstruct, run, sequence_lp)

AFTER_FIRST = {0: lambda pub: len(pub) >= 1, 1: lambda pub: len(pub) >= 2}


def instance(name, s, eps, witnesses='complete', leak=None):
    base = BaseGame(name)
    o = 1 - s
    bp = blueprint(base, eps, 0)
    F = Frontier(base, AFTER_FIRST[s] if name != 'perturbed' else AFTER_FIRST[0])
    port = F.label_portfolio(s, bp[s], kuhn_labels if name.startswith('kuhn') else matrix_labels)
    W = F.complete(o) if witnesses == 'complete' else F.single(o, bp[o])
    rules = AugmentedRules(F, s, port, W, leak=leak)
    return base, bp, F, rules, AugmentedGame(rules)


class InformationTests(unittest.TestCase):
    def test_f68_keys_and_perfect_recall(self):
        """The rival's frontier key excludes k, the searcher's excludes j; every new infoset refines only its
        owner's original information (ImplicitGame itself raises on imperfect recall)."""
        for name in ('kuhn', 'kuhn13'):
            base, bp, F, rules, g = instance(name, 0, .03)
            self.assertEqual(audit_information(g), [])
            rival_rows = [i for i, (tag, p, _) in g.rows.items() if tag == 'riv']
            own_rows = [i for i, (tag, p, _) in g.rows.items() if tag == 'own']
            self.assertTrue(rival_rows and own_rows)
            for i in rival_rows:                 # every history of a rival frontier infoset, under every k
                n = len(rules.portfolio[base.info(g.histories[i][0][0], 0)])
                ks = {k for _, k in g.histories[i]}
                self.assertEqual(ks, set(range(n)))
                self.assertEqual(g.rows[i][1], 1)
            for i in own_rows:                   # the searcher chooses before j exists
                self.assertEqual(g.rows[i][1], 0)
                self.assertTrue(all(k is None for _, k in g.histories[i]))

    def test_f68_leaky_variants_fail(self):
        """Negative controls: putting k, or the searcher's private information, into the rival's key is detected."""
        for leak in ('k', 'card'):
            *_, g = instance('kuhn', 0, .03, leak=leak)
            self.assertTrue(audit_information(g), leak)

    def test_f73_types_include_private_state(self):
        """Erratum regression: Kuhn rival types are keyed by the card even though the rival has not acted."""
        for name, n in (('kuhn', 3), ('kuhn13', 13)):
            base = BaseGame(name)
            F = Frontier(base, AFTER_FIRST[0])
            self.assertEqual(len(F.types[1]), 2 * n)           # (card, public 'check' or 'bet')
            for t, tree in F.types[1].items():
                self.assertEqual(len({base.info(h, 1)[1] for h in tree.histories}), 1)
                self.assertEqual(t[1], base.info(tree.histories[0], 1)[1])
            self.assertEqual(len(F.types[0]), 2 * n)


class OracleTests(unittest.TestCase):
    def test_restricted_optimum_matches_a_lp(self):
        """V_R* from our LP on the augmented game equals agent A's restricted-frontier LP (s9_lp.Frontier)."""
        import s9_lp
        from s9_sequence import SequenceForm
        for name, s, eps in (('perturbed', 0, .3), ('kuhn', 0, .03), ('kuhn', 1, .03)):
            for wit in ('{bp}', 'complete'):
                base, bp, F, rules, g = instance(name, s, eps, wit)
                M = TreeMap(name, base)
                sf = SequenceForm(M.tree)
                rowkey = {r: k for k, r in M.row.items()}
                bpp = sf.uniform_policy()
                for st in bp:
                    for k, b in st.items():
                        bpp[M.row[k], :len(b)] = b
                Lf = 2 if (s == 1 and name != 'perturbed') else 1
                key = lambda p, i: rowkey[i][1][0][:Lf] if len(rowkey[i][1][0]) >= Lf else None
                labels = (lambda i: kuhn_labels(rowkey[i])) if name.startswith('kuhn') else \
                    (lambda i: matrix_labels(rowkey[i]))
                A = s9_lp.Frontier(sf, s, key, labels)
                own = A.plan_sets(s, A.biased(s, bpp))
                Wa = A.plan_sets(1 - s, [bpp]) if wit == '{bp}' else None
                self.assertAlmostEqual(sequence_lp(BaseGame(rules), s)['value'], A.solve(bpp, Wa, own).fun,
                                       delta=1e-9)

    def test_blueprint_definition(self):
        """Blueprints reproduce the C5 definition's E_bp (C5 c5_proc A, 4 decimals)."""
        for name, s, eps, target in (('perturbed', 0, .3, -.4440), ('kuhn', 0, .03, .0670), ('kuhn', 1, .03, -.0323),
                                     ('kuhn13', 0, .03, .0711), ('kuhn13', 1, .3, .0492)):
            base = BaseGame(name)
            bp = blueprint(base, eps, 0)
            self.assertAlmostEqual(best_response(base, bp[s], 1 - s)[0], target, delta=5e-5)

    def test_own_best_response_matches_repository(self):
        rng = np.random.default_rng(3)
        for name in ('perturbed', 'kuhn', 'kuhn13'):
            base = BaseGame(name)
            M = TreeMap(name, base)
            strat = {k: rng.dirichlet(np.ones(v['n'])) for k, v in infosets(base).items()}
            ours = [best_response(base, strat, p)[0] for p in (0, 1)]
            np.testing.assert_allclose(ours, M.best_responses(strat), atol=1e-12)


class SolverTests(unittest.TestCase):
    def test_pdcfr_parity_rps_star(self):
        """F69 on RPS*: PDCFR+ average R - V_R* <= 1e-4 within 1000 iterations (here already at 100)."""
        for wit in ('{bp}', 'complete'):
            base, bp, F, rules, g = instance('perturbed', 0, .3, wit)
            VR = sequence_lp(BaseGame(rules), 0)['value']
            state = run(g, 'pdcfr+', 100)
            R = g.best_responses(normalized(state[2], g.counts))[1]
            self.assertLessEqual(R - VR, 1e-4)
            self.assertGreaterEqual(R - VR, -1e-12)

    def test_f71_reconstruction_equals_mixture(self):
        """KP3 s=0 with the 4-member portfolio and complete witnesses: the reconstructed original-game strategy's
        exact E equals the restricted best response R (the mixture's value against an exact rival), and its value
        against 20 random rivals equals the augmented-game mixture value."""
        base, bp, F, rules, g = instance('kuhn', 0, .03)
        state = run(g, 'pdcfr+', 50)
        avg = normalized(state[2], g.counts)
        aug = augmented_behaviour(g, avg, 0)
        x, completed = deploy(rules, aug, bp[0])
        self.assertAlmostEqual(best_response(base, x, 1)[0], g.best_responses(avg)[1], delta=1e-12)
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = {k: rng.dirichlet(np.ones(v['n'])) for k, v in infosets(base).items() if k[0] == 1}
            v_dep = expected(base, {**x, **y})
            v_mix = mixture_value(base, F, rules, aug, y)
            self.assertAlmostEqual(v_dep, v_mix, delta=1e-12)

    def test_f71_naive_counterexample(self):
        """Plan 1 = (a, then c), plan 2 = b: mixture 0.75; realization weighting 0.75; naive averaging 0.50.
        Shared support (P(a) = 0.9 / 0.1): 0.70 against 0.50."""
        I1, I2 = (0, 'I1'), (0, 'I2')
        tree = TypeTree('J', infos={I1: dict(n=2, parent=None), I2: dict(n=2, parent=(I1, 0))})

        def value(b):          # a -> (c: 1, d: 0); b -> 0.5
            return b[I1][0] * b[I2][0] + b[I1][1] * .5
        for p1, p2, mix in (((1., 1.), (0., 0.), .75), ((.9, 1.), (.1, 0.), .70)):
            plans = [{I1: np.array([p1[0], 1 - p1[0]]), I2: np.array([p1[1], 1 - p1[1]])},
                     {I1: np.array([p2[0], 1 - p2[0]]), I2: np.array([p2[1], 1 - p2[1]])}]
            self.assertAlmostEqual(.5 * value(plans[0]) + .5 * value(plans[1]), mix, delta=1e-12)
            rw, _ = reconstruct(tree, plans, [.5, .5])
            self.assertAlmostEqual(value(rw), mix, delta=1e-12)
            self.assertAlmostEqual(value(naive_average(tree, plans, [.5, .5])), .5, delta=1e-12)

    def test_f72_zero_reach_completion(self):
        """Zero-reach descendants: the completion is recorded and does not change any value."""
        I1, I2 = (0, 'I1'), (0, 'I2')
        tree = TypeTree('J', infos={I1: dict(n=2, parent=None), I2: dict(n=2, parent=(I1, 0))})
        plans = [{I1: np.array([0., 1.]), I2: np.array([1., 0.])}, {I1: np.array([0., 1.])}]
        a, comp_a = reconstruct(tree, plans, [.5, .5], fallback={I2: np.array([.3, .7])})
        b, comp_b = reconstruct(tree, plans, [.5, .5])
        self.assertEqual(comp_a, [I2])
        self.assertEqual(comp_b, [I2])
        np.testing.assert_allclose(a[I2], [.3, .7])
        np.testing.assert_allclose(a[I1], b[I1])
        for b_ in (a, b):
            self.assertAlmostEqual(b_[I1][0] * b_[I2][0] + b_[I1][1] * .5, .5, delta=1e-15)


class ParityTests(unittest.TestCase):
    """F69/F70 on KP with the repository's procedural PDCFR+ and agent A's LP (s9b_parity.Instance)."""

    def _run(self, label, name, s, eps, which, T):
        from s9b_parity import Instance, evaluate
        inst = Instance(label, name, s, eps)
        V_R, V_R_frontier = inst.V_R(which)
        self.assertLess(abs(V_R - V_R_frontier), 1e-9)
        self.assertLess(inst.blueprint_agreement, 1e-12)
        rules = AugmentedRules(inst.F, s, inst.portfolio, inst.witnesses(which))
        game = AugmentedGame(rules)
        state = run(game, 'pdcfr+', T)
        return evaluate(inst, rules, game, state, V_R), rules

    def test_f69_kp3(self):
        for s in (0, 1):
            ev, _ = self._run('KP3', 'kuhn', s, .03, 'complete', 1000)
            self.assertLessEqual(ev['R_avg'], 1e-4)
            self.assertGreaterEqual(ev['R_avg'], -1e-12)
            self.assertLess(abs(ev['ledger_closure']), 1e-12)

    def test_f69_f70_kp13_single_witness(self):
        """KP13 s=0 strong {bp}: R - V_R* <= 1e-4 by T = 100 (in fact < 1e-9) while the missing-continuation
        error is > 0.1: the augmented-game regret bounds only [R - V_R*]."""
        ev, rules = self._run('KP13', 'kuhn13', 0, .03, '{bp}', 100)
        self.assertLess(ev['R_avg'], 1e-9)
        self.assertGreater(ev['ledger']['missing'], .1)
        self.assertLess(abs(ev['ledger_closure']), 1e-12)
        self.assertLess(ev['E_avg_repo_check'], 1e-12)


class VectorTests(unittest.TestCase):
    """Blueprints from C5's equilibrium vertex (agent A's mapper, read as data): the LP-side quantities of finding 1
    agree with c5_proc A's printed values; with our vertex they do not (blueprint dependence, not an engine error)."""

    def test_c5_vertex_reproduces_printed_lp_values(self):
        from s9b_parity import Instance
        inst = Instance('KP13', 'kuhn13', 1, .3, eq='c5')
        self.assertLess(inst.blueprint_agreement, 1e-12)
        self.assertLess(abs(inst.V_R('{bp}')[0] - -.0879), 5.1e-5)
        self.assertLess(abs(inst.E_bp - .0492), 5.1e-5)
        ours = Instance('KP13', 'kuhn13', 1, .3, eq='ours')
        self.assertGreater(abs(ours.V_R('{bp}')[0] - -.0879), 1e-3)
        inst = Instance('KP13', 'kuhn13', 0, .03, eq='c5')
        self.assertLess(abs((inst.V_P - inst.V_star) - 1.02e-4), 5.1e-7)
        self.assertLess(abs(inst.V_R('{bp}')[0] - .0543), 5.1e-5)
        self.assertLess(abs(inst.E_bp - .0711), 5.1e-5)

    def test_vector_independent_structure(self):
        """F68 / F73 do not depend on the blueprint vertex: same rows, no information leaks."""
        from s9b_parity import Instance
        rows = []
        for eq in ('ours', 'c5'):
            inst = Instance('KP13', 'kuhn13', 0, .03, eq=eq)
            game = AugmentedGame(AugmentedRules(inst.F, 0, inst.portfolio, inst.witnesses('complete')))
            self.assertEqual(audit_information(game), [])
            rows.append(len(game.counts))
        self.assertEqual(rows[0], rows[1])

class C5TrajectoryTests(unittest.TestCase):
    """Findings 2 and 3 against C5's recorded trajectories (results/s9/s9b/c5-trajectory, read as data only)."""

    @classmethod
    def setUpClass(cls):
        from s9b_c5_trajectory import manifest
        cls.entries = {(e['game'], e['searcher'], e['witnesses']): e for e in manifest()['instances']}

    def test_key_map_is_a_bijection(self):
        import numpy as np_
        from s9b_c5_trajectory import DATA, Case
        for key in (('KP3', 1, '{bp}'), ('KP3', 0, 'complete'), ('KP13', 0, 'complete'), ('KP13', 1, 'complete')):
            e = self.entries[key]
            case = Case(e)
            z = np_.load(DATA / e['runs'][0]['file'])
            c5, row_of, cols, unmapped = case.key_map(z['keys'], z['offsets'])   # asserts the bijection
            self.assertEqual(sorted(row_of[row_of >= 0].tolist()), list(range(len(case.game.counts))))
            width = np_.diff(z['offsets'])
            self.assertTrue(all(width[j] == 1 for j in range(len(c5)) if row_of[j] < 0))
            for i, perm in cols.items():
                self.assertEqual(sorted(perm.tolist()), list(range(case.game.counts[i])))

    def test_first_divergence_rows(self):
        from s9b_c5_trajectory import compare
        r = compare(self.entries[('KP3', 1, '{bp}')], 'cfr+', T_metrics=False, T=200)
        self.assertIsNone(r['first_divergence']['iterate'])              # identical iterates through t = 200
        d = r['first_divergence']['average']
        self.assertEqual((d['t'], d['field'], d['key'], d['ours'], d['c5']), (1, 'avg_inc', [1, 1, 'c'], 1., 0.))
        self.assertEqual(r['acc_events_mismatch'], 0)                      # C5's per-history counts reproduced
        r = compare(self.entries[('KP3', 1, '{bp}')], 'pdcfr+', T_metrics=False, T=20)
        d = r['first_divergence_by_field']['R']                            # C5 freezes unvisited infosets
        self.assertEqual((d['t'], d['key'], d['acc_events']), (8, [1, 2, 'b'], 0))
        self.assertEqual(d['c5'], d['c5_previous'])
        self.assertGreater(r['zero_event_rows_frozen'], 0)
        self.assertEqual(r['zero_event_rows_updated'], 0)
        r = compare(self.entries[('KP13', 0, 'complete')], 'cfr+', T_metrics=False, T=2)
        d = r['first_divergence']['iterate']                               # exact tie broken by round-off at t = 1
        self.assertEqual((d['t'], d['field'], d['key']), (1, 'pol', ['F', 0, [3, 'c']]))

    def test_c5_averaging_rule_reproduces_printed_metrics(self):
        """Our iterates + C5's per-visited-history accumulation = C5's average metrics; our convention differs."""
        from s9b_c5_trajectory import compare
        r = compare(self.entries[('KP3', 1, '{bp}')], 'cfr+', T=100)
        for T in ('10', '100'):
            m = r['metrics'][T]
            self.assertLess(abs(m['c5_rule_avg'] - m['c5']['avg']), 1e-15)
            self.assertLess(abs(m['ours_cur'] - m['c5']['cur']), 1e-15)
            self.assertGreater(abs(m['ours_avg'] - m['c5']['avg']), 1e-5)

    def test_duplicates_value_invariance_and_trajectory_non_invariance(self):
        from s9b_duplicates import study
        rec = study(self.entries[('KP3', 0, 'complete')])
        self.assertEqual(rec['duplicate_members'], 2)
        self.assertLess(rec['value_invariance'], 1e-12)                    # V_R*(a) = V_R*(b) = V_R*(c)
        self.assertLess(abs(rec['V_R']['a'] - rec['V_R_A']), 1e-9)
        for algo in ('cfr+', 'pdcfr+'):
            res = rec['runs'][algo]
            for r in ('a', 'c'):
                self.assertTrue(all(p['deploy_merge_invariance'] < 1e-14 for p in res[r]))
            # trajectory non-invariance, asserted as a difference
            self.assertGreater(abs(res['a'][0]['R_avg_minus_V'] - res['b'][0]['R_avg_minus_V']), 1e-4)
            self.assertGreater(res['deployed_difference']['a-b T=10'], 1e-3)

if __name__ == '__main__':
    unittest.main()
