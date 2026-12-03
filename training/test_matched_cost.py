# SPDX-License-Identifier: BSL-1.0
"""Matched-cost harness infrastructure (H1, KP3/KP13): unit tests on tiny deterministic SMOKE inputs only.

Nothing here is an experiment and no record produced here is certifiable: the smoke run uses this repository's S6
KP3 checkpoints as stand-in networks for two rows of four rounds. Needs cpp-ext/build (extension 0.2.0).

Covered: record validation (schema, component identity, score-cost pairing, certifiability, no smoke under
results/), lifecycle accounting (work split, certificate charging, amortization), the Shapley split, the gates and
the refusal before loading anything, the counting allocator (absolute and incremental memory), the H1 decomposition
helpers, and the report (inactive, no verdict). Set NEGAMIX_CONTROLLER to a read-only calibration-controller
checkout to also exercise the certified-lane and #104 ladder loading.
"""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import matched_cost_gates as gates
import matched_cost_h1 as h1
import matched_cost_h1_analysis as analysis
import matched_cost_report as report
import native_provider
from matched_cost_decompose import direct_policy, microbenchmark, record_stream, replay, shapley
from matched_cost_lifecycle import Call, LifecycleError, Profile, Sequence
from matched_cost_memory import build_counter, counter_environment
from matched_cost_schema import validate, write_record
from native_s0_driver import ENGINE_REF, InvalidReport, Refusal

ROOT = Path(__file__).resolve().parent.parent
KUHN = 'results/negamix-nnue/q3/R-E/kuhn-{}/checkpoint.pt.gz'
SEARCH = dict(horizon='d1', iterations=256, check=16, tau=1e-2, rounds_per_row=4, rows=2)


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def smoke_plan(**extra):
    src = {str(s): dict(kind='checkpoint', path=KUHN.format(s), sha256=sha(KUHN.format(s))) for s in (0, 42)}
    plan = dict(schema=h1.PLAN_SCHEMA, hypothesis='H1', game='kuhn', controller=None, s8_revision=ENGINE_REF,
                extension_revision=None, extension_tree=None, seeds=[0, 42], search=dict(SEARCH),
                networks=[dict(id='a', status='exploratory', width=[256, 64], seeds=src),
                          dict(id='b', status='exploratory', width=[256, 64], seeds=src)])
    plan.update(extra)
    return plan


class SmokeRun(unittest.TestCase):
    """One smoke run shared by the record, report and memory checks."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='matched-cost-test-'))
        (cls.tmp/'plan.json').write_text(json.dumps(smoke_plan()))
        cls.paths = h1.run(cls.tmp/'plan.json', cls.tmp/'out', smoke=True, scratch=cls.tmp/'scratch')
        cls.records = [json.loads(p.read_text()) for p in cls.paths]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_smoke_records_are_never_certifiable(self):
        self.assertEqual(len(self.records), 2*2*SEARCH['rows'])
        for r in self.records:
            self.assertTrue(r['smoke'])
            self.assertFalse(r['certifiable'])
            self.assertEqual(r['game'], 'kp3')
            self.assertEqual(r['provenance']['inference_backend']['native_cpp'], True)
            self.assertEqual(r['provenance']['inference_backend']['python_dispatch_per_call'], False)

    def test_cost_identity_lifecycle_and_budget(self):
        for r in self.records:
            w = r['cost']['wall_ns']
            parts = sum(w[k] for k in ('inference', 'optimization', 'allocation', 'correction', 'stitching',
                                       'dispatch', 'other')) + sum(w['certification'].values())
            self.assertEqual(parts, w['total'])
            self.assertEqual(r['lifecycle']['L1']['max_ns'], w['per_decision_max'])
            self.assertEqual(r['lifecycle']['L3']['total_ns'], w['total'])
            self.assertEqual(r['lifecycle']['level'], 'L3')
            self.assertEqual(r['budget']['source'], 'smoke_override')
            self.assertGreater(r['cost']['work']['network_evaluations'], 0)

    def test_history_visits_are_the_audited_components(self):
        for r in self.records:
            hv = r['cost']['work']['history_visits']
            self.assertEqual(set(hv), {'total', *h1.HISTORY_COMPONENTS})
            self.assertEqual(hv['total'], sum(hv[k] for k in h1.HISTORY_COMPONENTS))
            self.assertGreater(hv['boundary'], 0)
            self.assertEqual(2*hv['commitment'], hv['certification_evaluation'])

    def test_frozen_direct_policy_and_signed_delta_search(self):
        for r in self.records:
            d = r['deployed']
            fp = d['direct_policy']
            self.assertEqual(fp['exploitability'], d['direct_policy_exploitability'])
            self.assertAlmostEqual(d['delta_search']['value'], d['exploitability'] - fp['exploitability'], places=12)
            self.assertGreater(fp['network_evaluations'], 0)
            self.assertGreater(fp['inference']['inference_ns'], 0)
            self.assertFalse(fp['charged_to_searched_arm'])
            self.assertEqual(fp['dense_macs'], fp['network_evaluations']*r['arm']['network']['dense_macs_per_forward'])

    def test_memory_is_absolute_and_incremental(self):
        r = self.records[-1]
        m = r['cost']['memory']
        if not r['host']['allocation_counter']:
            self.skipTest('no C compiler for the allocation counter')
        self.assertGreaterEqual(m['live_allocated_bytes']['start'], m['network_parameter_bytes'])
        self.assertGreaterEqual(m['absolute_peak_allocated_bytes'], m['live_allocated_bytes']['end'])
        self.assertGreater(m['incremental_peak_bytes'], 0)

    def test_record_validation_rules(self):
        base = self.records[0]
        validate(copy.deepcopy(base))
        bad = copy.deepcopy(base)
        bad['cost']['wall_ns']['inference'] += 10**9
        with self.assertRaises(InvalidReport):
            validate(bad)
        bad = copy.deepcopy(base)
        bad['deployed']['score_kind'] = bad['cost']['pairing']['score_kind'] = 'mixture'
        with self.assertRaises(InvalidReport):              # mixture strength with a non-summed cost
            validate(bad)
        bad = copy.deepcopy(base)
        bad['certifiable'] = True
        with self.assertRaises(InvalidReport):              # failed gates, smoke, override budget
            validate(bad)
        bad = copy.deepcopy(base)
        bad['lifecycle']['L1']['max_ns'] += 1
        with self.assertRaises(InvalidReport):
            validate(bad)
        with self.assertRaises(InvalidReport):              # smoke records never under results/
            write_record(ROOT/'results'/'matched-cost'/'smoke.json', copy.deepcopy(base))

    def test_report_is_inactive_without_certifiable_records(self):
        summary = report.summarize(self.records)
        self.assertEqual(len(summary), 4)
        self.assertTrue(all(c['status'].startswith('inactive') for c in summary))
        paired = report.paired(summary, 'kp3')
        self.assertIsNone(paired['verdict'])
        self.assertTrue(paired['status'].startswith('inactive'))


class Lifecycle(unittest.TestCase):
    def test_split_close_and_profile(self):
        c = Call('root', 0)
        c.charge('inference', 100)
        c.split_by_work(901, {'optimization': 1, 'correction': 2})
        self.assertEqual(c.ns['optimization'] + c.ns['correction'], 901)
        self.assertEqual(c.estimated, {'optimization', 'correction'})
        with self.assertRaises(LifecycleError):
            Profile().add(c)                                # not closed
        with self.assertRaises(LifecycleError):
            c.close(10)                                     # components exceed the measured call
        c.close(1100)
        self.assertEqual(c.ns['other'], 99)
        self.assertEqual(Profile().add(c).total_ns, 1100)

    def test_certificates_are_charged_where_they_happen_and_amortized_over_realized_use(self):
        seq = Sequence()
        first = Call('decision', 1)
        first.certificate('build', 'R2', 1680)
        first.certificate('use', 'R2', 9)
        first.close(1)
        seq.add(first)
        for _ in range(3):
            c = Call('decision', 1)
            c.certificate('use', 'R2', 9)
            c.close(1)
            seq.add(c)
        out = seq.amortized_certification(full_visits=511)
        self.assertEqual(out['decisions_served'], {'R2': 4})
        self.assertAlmostEqual(out['per_decision'][0], 9 + 1680/4)
        self.assertAlmostEqual(out['break_even_decisions'], 1680/502)    # the S(4) number, 3.3


class Decomposition(unittest.TestCase):
    def test_shapley_split_is_exact_and_antisymmetric(self):
        a = dict(E=1000, t_inf=40., K=30, t_corr=5000., R=1e6)
        b = dict(E=1200, t_inf=25., K=45, t_corr=4800., R=1.1e6)
        ab, ba = shapley(a, b), shapley(b, a)
        self.assertAlmostEqual(ab['sum'], ab['difference'], places=6)
        for k in ('inference_price', 'evaluation_count', 'correction', 'remainder'):
            self.assertAlmostEqual(ab[k], -ba[k], places=6)

    def test_helpers_on_a_smoke_stream(self):
        from neural_boundary import FrozenNetwork
        ns = native_provider.load_module()
        frozen = FrozenNetwork(str(ROOT/KUHN.format(0)))
        a, b = native_provider.from_frozen(frozen, ns), native_provider.from_frozen(frozen, ns)
        direct = direct_policy(a, ns, 'kuhn')
        self.assertTrue(np.isfinite(direct['exploitability']) and direct['exploitability'] >= 0)
        # the frozen direct policy carries its own native inference cost (Codex on #112, comment 7390829559)
        self.assertGreater(direct['construction_ns'], 0)
        self.assertGreater(direct['network_evaluations'], 0)
        self.assertEqual(direct['inference']['states_evaluated'], direct['network_evaluations'])
        self.assertGreater(direct['inference']['forwards'], 0)
        stream = record_stream(ns, a, 'kuhn', SEARCH, 2)
        self.assertGreater(len(stream), 0)
        bench = microbenchmark(dict(a=a, b=b), ns, 'kuhn', 'd1', stream, repeats=2)
        self.assertEqual(bench['a']['forwards_per_pass'], bench['b']['forwards_per_pass'])
        self.assertGreater(bench['a']['ns_per_forward'], 0)
        ra, rb = replay(a, ns, 'kuhn', SEARCH, stream), replay(b, ns, 'kuhn', SEARCH, stream)
        self.assertEqual({k: v for k, v in ra.items() if k != 'correction_ns'},
                         {k: v for k, v in rb.items() if k != 'correction_ns'})   # identical networks, identical contexts


class Gates(unittest.TestCase):
    MATRIX = {'games': {'kuhn': {'S0': {'status': 'Blocked', 'reason': 'native S8 evaluation has not run',
                                        's8_revision': ENGINE_REF},
                                 'E': {'status': 'Certified', 'identity': {'config': {'width': [128, 32]}},
                                       'seeds': {'0': {'artifact': {'sha256': 'aa'}},
                                                 '42': {'artifact': {'sha256': 'bb'}}}}}}}

    def test_s0_gate(self):
        self.assertEqual(gates.g_s0(None, 'kuhn')['status'], 'fail')
        self.assertEqual(gates.g_s0(self.MATRIX, 'kuhn')['status'], 'fail')
        m = copy.deepcopy(self.MATRIX)
        m['games']['kuhn']['S0'] = dict(status='Certified', s8_revision='0'*40)
        self.assertEqual(gates.g_s0(m, 'kuhn')['status'], 'fail')         # wrong engine revision
        m['games']['kuhn']['S0']['s8_revision'] = ENGINE_REF
        self.assertEqual(gates.g_s0(m, 'kuhn')['status'], 'pass')
        m['games']['kuhn']['S0'] = dict(status='Certified', engine_revision=ENGINE_REF, scope='root-mode')
        self.assertEqual(gates.g_s0(m, 'kuhn')['status'], 'pass')          # the controller's field name (4ffdf2b)
        m['games']['kuhn']['S0']['engine_revision'] = ENGINE_REF[:7]
        self.assertEqual(gates.g_s0(m, 'kuhn')['status'], 'fail')          # the full pin is required
        m['games']['kuhn']['S0'] = dict(status='Certified', engine_revision=ENGINE_REF, scope='resolve-mode')
        self.assertEqual(gates.g_s0(m, 'kuhn')['status'], 'fail')          # H1 deploys in root mode
        m['games']['kuhn']['S0'] = dict(status='Certified')
        self.assertEqual(gates.g_s0(m, 'kuhn')['status'], 'fail')          # no revision recorded

    def test_network_gate(self):
        ok = dict(id='n', status='certified', width=[128, 32], seeds={'0': {'sha256': 'aa'}, '42': {'sha256': 'bb'}})
        self.assertEqual(gates.g_net(self.MATRIX, 'kuhn', [ok])['status'], 'pass')
        for change in (dict(width=[256, 64]), dict(seeds={'0': {'sha256': 'xx'}, '42': {'sha256': 'bb'}}),
                       dict(status='unknown')):
            self.assertEqual(gates.g_net(self.MATRIX, 'kuhn', [dict(ok, **change)])['status'], 'fail')
        exp = gates.g_net(self.MATRIX, 'kuhn', [dict(ok, status='exploratory', width=[256, 64])])
        self.assertEqual(exp['evidence']['networks']['n']['status'], 'exploratory')

    def test_refusal_happens_before_anything_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = Path(tmp)/'controller'
            (controller/'results'/'calibration'/'report').mkdir(parents=True)
            (controller/gates.MATRIX).write_text(json.dumps(self.MATRIX))
            plan = smoke_plan(controller=str(controller))
            for n in plan['networks']:                       # unreachable checkpoints: never touched
                n['seeds'] = {s: dict(kind='resume-zip', archive='missing.zip', member='x', sha256='0')
                              for s in n['seeds']}
            (Path(tmp)/'plan.json').write_text(json.dumps(plan))
            with self.assertRaises(Refusal) as ctx:
                h1.run(Path(tmp)/'plan.json', Path(tmp)/'out')
            self.assertIn('G-S0', str(ctx.exception))
            self.assertFalse((Path(tmp)/'out').exists())
            code = h1.main([str(Path(tmp)/'plan.json'), str(Path(tmp)/'out')])
            self.assertEqual(code, 3)

    def test_plan_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (dict(game='leduc'), dict(decision_budget=dict(version=2, move_budget_ns=1)),
                        dict(hypothesis='H2')):
                (Path(tmp)/'p.json').write_text(json.dumps(smoke_plan(**bad)))
                with self.assertRaises(Refusal):
                    h1.load_plan(Path(tmp)/'p.json')

    def test_require_names_every_failed_gate(self):
        g = {k: gates.gate('pass') for k in gates.REQUIRED['H1']}
        gates.require(g, 'H1')
        g['G-WORK'] = gates.gate('fail', reason='audit missing')
        with self.assertRaises(Refusal) as ctx:
            gates.require(g, 'H1')
        self.assertEqual(json.loads(str(ctx.exception))['failed'], {'G-WORK': 'audit missing'})


class Memory(unittest.TestCase):
    def test_counter_measures_absolute_and_incremental_bytes(self):
        if shutil.which('cc') is None and shutil.which('gcc') is None:
            self.skipTest('no C compiler')
        with tempfile.TemporaryDirectory() as tmp:
            so = build_counter(Path(tmp)/'alloc_counter.so')
            code = ('import json, numpy as np\nfrom matched_cost_memory import MemoryMeter\nm = MemoryMeter()\n'
                    'm.set_baseline()\nkeep = np.ones(10**6)\ns = m.begin()\nx = np.ones(2*10**6)\ndel x\n'
                    'print(json.dumps(dict(available=m.available, call=m.end(s))))')
            out = subprocess.run([sys.executable, '-c', code], env=counter_environment(so), cwd=str(ROOT/'training'),
                                 capture_output=True, text=True, check=True).stdout
            data = json.loads(out)
            self.assertTrue(data['available'])
            call = data['call']
            self.assertGreaterEqual(call['start'], 8*10**6)              # the live array is counted
            self.assertGreaterEqual(call['incremental_peak'], 16*10**6)  # the transient array
            self.assertLess(abs(call['end'] - call['start']), 10**5)      # freed again


@unittest.skipUnless(os.environ.get('NEGAMIX_CONTROLLER'), 'set NEGAMIX_CONTROLLER to a controller checkout')
class ControllerRoute(unittest.TestCase):
    """Smoke over the real certified lane and the #104 ladder (read-only; still not an experiment)."""

    def test_kp3_certified_lane_and_ladder_pass_the_loading_gates(self):
        controller = os.environ['NEGAMIX_CONTROLLER']
        with tempfile.TemporaryDirectory() as tmp:
            plan = h1.kp_plan(controller, 'kuhn', None, None, dict(SEARCH, rows=1))
            (Path(tmp)/'plan.json').write_text(json.dumps(plan))
            with self.assertRaises(Refusal):                # S0 is not certified: the real run refuses
                h1.run(Path(tmp)/'plan.json', Path(tmp)/'out')
            paths = h1.run(Path(tmp)/'plan.json', Path(tmp)/'smoke', smoke=True, scratch=Path(tmp)/'scratch')
            g = json.loads(paths[0].read_text())['gates']
            for name in ('G-LADDER', 'G-INF', 'G-SCORE', 'G-NET', 'G-NATIVE'):
                self.assertEqual(g[name]['status'], 'pass', name)
            self.assertEqual(g['G-S0']['status'], 'fail')


class H1Protocol(unittest.TestCase):
    """Design 9 (H1): interleaved repeats in ABBA order, the zero-search point on every curve, target crossings on
    measured rows only, and the full-depth / stored-mode anchors on the pinned engine."""

    def test_abba_interleaving(self):
        specs = [dict(network=dict(id=n), seed=s) for n in ('a', 'b') for s in (0, 42)]
        order = [[(x['network']['id'], x['seed']) for x in rep] for rep in h1.interleaving(specs, 4)]
        self.assertEqual(order[0], [('a', 0), ('b', 0), ('a', 42), ('b', 42)])
        self.assertEqual(order[1], [('b', 0), ('a', 0), ('b', 42), ('a', 42)])
        self.assertEqual(order[2], order[0])
        self.assertEqual(order[3], order[1])

    def test_zero_search_point_and_crossing(self):
        def rec(row, nc):
            return dict(budget=dict(value=row), arm=dict(hyperparameters=dict(rounds_per_row=256)),
                        deployed=dict(exploitability=nc, delta_search=dict(value=nc - .02)),
                        cost=dict(wall_ns=dict(total=row*10), work=dict(history_visits=dict(total=row*100),
                                                                       interventions=row, public_expansions=row),
                                  memory=dict(absolute_peak_allocated_bytes=1)))
        rs = [rec(1, 5.), rec(2, .9), rec(3, .5)]
        direct = dict(exploitability=.02, construction_ns=7, network_evaluations=4)
        pts = analysis.curve(rs, direct)
        self.assertEqual(pts[0]['row'], 0)
        self.assertEqual((pts[0]['exploitability'], pts[0]['history_visits'], pts[0]['delta_search']), (.02, 0, 0.))
        self.assertEqual([p['row'] for p in pts], [0, 1, 2, 3])
        self.assertEqual(analysis.crossing(rs, 1.), 2)
        self.assertIsNone(analysis.crossing(rs, .1))                   # censored: no interpolation

    def test_anchors_on_the_pinned_engine(self):
        ns = native_provider.load_module()
        conf = dict(horizon='d1', iterations=256, check=16, tau=2e-4, rounds_per_row=64, rows=1)
        ref = analysis.anchor_search(ns, 'kuhn', conf, 'ref-full-depth')
        ref.advance(64)
        self.assertIsNone(ref.stitch_accumulated())                    # full depth deploys its own average
        self.assertLess(float(ns.exploit('kuhn', ref.stitch(True))), 1e-3)
        stored = analysis.anchor_search(ns, 'kuhn', conf, 'stored-nested')
        stored.advance(64)
        w = stored.work()
        self.assertGreater(w['nested_histories'], 0)
        self.assertEqual(w['neural_calls'], 0)                         # no network: zero inference
        self.assertTrue(np.isfinite(float(ns.exploit('kuhn', stored.stitch_accumulated()))))


if __name__ == '__main__':
    unittest.main()
