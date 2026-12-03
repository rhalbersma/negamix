# SPDX-License-Identifier: BSL-1.0
"""Native S0 adapter: contract, refusals, inference parity and (with a controller checkout) the controller's own gate.

Cheap and deterministic (Kuhn, seconds). The controller tests run against a read-only checkout of
research/calibration-controller named by NEGAMIX_CONTROLLER_ROOT and are skipped without one."""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import native_s0_driver as driver

ROOT = Path(__file__).resolve().parent.parent
KUHN = ROOT/'results'/'negamix-nnue'/'q3'/'R-E'/'kuhn-0'/'checkpoint.pt.gz'
LEDUC = ROOT/'results'/'quantal-logspace'/'E-quantal-log-1024'/'leduc-0'/'checkpoint.pt.gz'
CONTROLLER = os.environ.get('NEGAMIX_CONTROLLER_ROOT')


def export(checkpoint, controller, directory):
    out = Path(directory)/'export.npz'
    subprocess.run([sys.executable, '-I', str(Path(driver.__file__).with_name('s0_export.py')), str(controller),
                    str(checkpoint), str(out)], check=True, capture_output=True)
    with np.load(out) as data:
        return driver.Export({k: data[k] for k in data.files})


def plan(directory, game='kuhn', revision=driver.ENGINE_REF, **extra):
    ws = Path(directory)/'ws'
    (ws/'ck').mkdir(parents=True, exist_ok=True)
    shutil.copy(KUHN, ws/'ck'/'kuhn.pt.gz')
    h = hashlib.sha256((ws/'ck'/'kuhn.pt.gz').read_bytes()).hexdigest()
    p = dict(game=game, parent='0'*64, target=.05, s8_revision=revision, workspace=str(ws), seats=2, seeds=[0, 42],
             window=2, checkpoints={s: dict(path='ck/kuhn.pt.gz', sha256=h) for s in ('0', '42')}, **extra)
    path = Path(directory)/'plan.json'
    path.write_text(json.dumps(p))
    return path, p


class Contract(unittest.TestCase):
    def test_identifier_is_the_canonical_sha256(self):
        value = dict(b=[1, 2.5], a='x', checkpoints={0: dict(path='p', sha256='s'), 42: {}}, seeds=(0, 42))
        canonical = '{"a":"x","b":[1,2.5],"checkpoints":{"0":{"path":"p","sha256":"s"},"42":{}},"seeds":[0,42]}'
        self.assertEqual(driver.identifier(value), hashlib.sha256(canonical.encode()).hexdigest())
        # the controller hashes the plan before writing it; the driver hashes it after reading it back
        self.assertEqual(driver.identifier(value), driver.identifier(json.loads(json.dumps(value, sort_keys=True))))

    def test_refusals_write_no_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp)/'result.json'
            for kw, message in ((dict(game='lp13'), 'integration-dependent'), (dict(game='mia'), 'no native rules'),
                                (dict(revision='0'*40), 'pins engine'), (dict(extra=1), 'plan keys')):
                path, _ = plan(tmp, **kw)
                with self.assertRaisesRegex(driver.Refusal, message):
                    driver.run(path, result)
                self.assertFalse(result.exists())
            path, p = plan(tmp)
            p['checkpoints']['42']['sha256'] = '0'*64
            path.write_text(json.dumps(p))
            os.environ.setdefault('NEGAMIX_CONTROLLER_ROOT', str(ROOT))
            with self.assertRaisesRegex(driver.Refusal, 'incompatible checkpoint'):
                driver.run(path, result)
            self.assertFalse(result.exists())
            self.assertEqual(driver.main([str(path), str(result)]), 3)

    def test_multiset_difference(self):
        a, b = np.array([1, 2, 2, 5, 7]), np.array([2, 5, 5, 9])
        self.assertEqual(driver.multiset_difference(a, b).tolist(), [1, 2, 7])
        self.assertEqual(driver.multiset_difference(b, a).tolist(), [5, 9])


class Inference(unittest.TestCase):
    def test_incremental_accumulators_and_outputs_match_the_full_recompute(self):
        # exporting with this repository's own training code (identical NegamixNNUE) as the reference
        for checkpoint, native in ((KUHN, 'kuhn'), (LEDUC, 'leduc')):
            with tempfile.TemporaryDirectory() as tmp:
                ex = export(checkpoint, ROOT/'training', tmp)
            net, model = driver.engine_network(ex, native)
            p = driver.parity(model, ex)
            for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs'):
                self.assertLessEqual(p[k], 1e-12, (native, k))
            self.assertGreater(p['accumulator_feature_updates'], 0)
            # the engine-facing evaluator returns the same values as the training network at a boundary request
            with gzip.open(checkpoint, 'rb') as s:
                data = torch.load(s, weights_only=False)
            self.assertEqual(net.parameters(), sum(v.numel() for v in data['playing'].values()))

    def test_chart_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            ex = export(KUHN, ROOT/'training', tmp)
        ex['row_rank'] = ex['row_rank'][::-1].copy()
        with self.assertRaisesRegex(driver.Refusal, 'chart field row_rank'):
            driver.engine_network(ex, 'kuhn')


class Trials(unittest.TestCase):
    def test_kuhn_smoke_result_satisfies_the_contract(self):
        os.environ.setdefault('NEGAMIX_CONTROLLER_ROOT', str(ROOT))
        with tempfile.TemporaryDirectory() as tmp:
            path, p = plan(tmp)
            result = driver.run(path, Path(tmp)/'result.json')
        self.assertEqual(result['request_id'], driver.identifier(p))
        self.assertEqual((result['engine_revision'], result['backend'], result['range_mode'], result['optimizer']),
                         (driver.ENGINE_REF, 'native-c++', 'explicit', 'pdcfr+'))
        for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs'):
            self.assertLessEqual(result['parity'][k], 1e-8)
        self.assertEqual(result['budget']['status'], 'provisional')
        self.assertFalse(result['inference']['native_cpp'])
        self.assertEqual(set(result['trials']), {'0', '42'})
        for rows in result['trials'].values():
            self.assertEqual([r['fit'] for r in rows], [1, 2, 3, 4])
            for r in rows:
                for k in ('exact_deployed', 'move_ns', 'public_expansions', 'private_histories', 'regret_updates',
                          'nnue_evaluations', 'peak_bytes', 'persistent_bytes', 'interventions'):
                    self.assertTrue(np.isfinite(r[k]) and r[k] >= 0, k)
                self.assertNotIn('adam_steps', r)              # window_result would apply its Adam-clock check
            for k in ('private_histories', 'regret_updates', 'nnue_evaluations'):
                self.assertEqual(rows[-1][f'cumulative_{k}'], sum(r[k] for r in rows))
            self.assertEqual(rows[-1]['cumulative_ns'], sum(r['move_ns'] for r in rows))
        # deterministic search: both seeds use the same checkpoint here, so their trajectories coincide
        a, b = (np.array([r['exact_deployed'] for r in rows]) for rows in result['trials'].values())
        self.assertTrue(np.array_equal(a, b))


class Verification(unittest.TestCase):
    def test_game_adapter_verification_on_kuhn(self):
        import s0_verification as v
        from native_search import load
        with tempfile.TemporaryDirectory() as tmp:
            ref = v.chart(ROOT/'training', 'kuhn', tmp)          # this repository's chart code as the reference
        out = v.verify(load(), 'kuhn', ref)
        self.assertTrue(out['passed'], out)
        self.assertAlmostEqual(out['lp']['value'], -1/18, places=12)
        ref['row_obs'] = ref['row_obs'][::-1].copy()
        self.assertFalse(v.verify(load(), 'kuhn', ref)['passed'])

    def test_games_without_native_rules_are_reported_not_verified(self):
        import s0_verification as v
        self.assertEqual({g for g, n in v.GAMES.items() if n is None}, set(v.REQUIREMENTS))


@unittest.skipUnless(CONTROLLER, 'set NEGAMIX_CONTROLLER_ROOT to a read-only research/calibration-controller checkout')
class Controller(unittest.TestCase):
    def test_the_controller_gate_accepts_the_report(self):
        sys.path.insert(0, str(Path(CONTROLLER)/'training'))
        try:
            from calibrate import search_stage
            from calibration_state import component, identifier
        finally:
            sys.path.pop(0)
        self.assertEqual(identifier({'z': [0, 42], 'a': 1.5}), driver.identifier({'z': [0, 42], 'a': 1.5}))
        with tempfile.TemporaryDirectory() as tmp:
            _, p = plan(tmp)
            ws = Path(p['workspace'])
            art = component(ws/'ck'/'kuhn.pt.gz', ws)
            cert = dict(status='Certified', seeds={'0': dict(artifact=art), '42': dict(artifact=art)})
            out = search_stage(Namespace(s0_driver=Path(driver.__file__), output=ws, s0_timeout=600), 'kuhn', cert, .05)
            self.assertEqual(out['status'], 'Certified', out)       # a smoke threshold of 50 milli, not a calibration
            report = json.loads((ws/out['artifact']['path']).read_text())
            self.assertEqual(report['request_id'], identifier(json.loads((ws/'kuhn'/'s0-plan.json').read_text())))

    def test_native_teacher_audit(self):
        out = subprocess.run([sys.executable, str(Path(driver.__file__).with_name('audit_native_teacher.py')),
                              '--controller', CONTROLLER], capture_output=True, text=True, check=True).stdout
        for name, row in json.loads(out)['games'].items():
            self.assertTrue(row['pdcfr_bitwise'] and row['resume_bitwise'] and row['python_bitwise'], name)
            self.assertTrue(all(row['engine_structure_equal'].values()) and row['clock_guard'], name)
            self.assertLessEqual(row['exploit_abs_diff'], 1e-12, name)


if __name__ == '__main__':
    unittest.main()


LP13_CHECKPOINT = '''
import sys, gzip, torch
from dataclasses import asdict
sys.path.insert(0, sys.argv[1])
from closed_loop_cfr import Experiment
from nnue_loop import NNUELoop, Setup
run = NNUELoop(Experiment(game='lp13', seed=0, mode='sparse', steps=128, batch=17, topology='materialized',
                          adam='persistent'), Setup(phase='E', recipe='equal'))
run.playing.initialize(7)
with gzip.open(sys.argv[2], 'wb') as s:
    torch.save(dict(cfg=asdict(run.cfg), setup=asdict(run.setup), state=run.state, playing=run.playing.state_dict(),
                    progress=dict(rounds=0)), s)
'''


class Decisions(unittest.TestCase):
    def test_resolve_mode_separates_per_decision_and_cumulative_work(self):
        os.environ.setdefault('NEGAMIX_CONTROLLER_ROOT', str(ROOT))
        with tempfile.TemporaryDirectory() as tmp:
            path, p = plan(tmp)
            config = Path(tmp)/'config.json'
            config.write_text(json.dumps(dict(contract=dict(decision_mode='resolve'))))
            os.environ['NEGAMIX_S0_CONFIG'] = str(config)
            try:
                result = driver.run(path, Path(tmp)/'result.json')
            finally:
                del os.environ['NEGAMIX_S0_CONFIG']
        self.assertEqual(result['contract']['decision_mode'], 'resolve')
        self.assertTrue(result['contract']['provisional'])
        for rows in result['trials'].values():
            for r in rows:
                self.assertGreater(r['invocations'], 1)
                self.assertLessEqual(r['move_ns'], r['row_ns'])
                self.assertGreaterEqual(r['move_ns'], r['root_ns'])
                self.assertEqual(sum(r['decision_status'].values()), r['invocations'] - 1)
            self.assertEqual(rows[-1]['cumulative_ns'], sum(r['row_ns'] for r in rows))

    def test_extension_games_need_an_extension_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = plan(tmp, game='lp13')
            with self.assertRaisesRegex(driver.Refusal, 'integration-dependent'):
                driver.run(path, Path(tmp)/'result.json')

    def test_blocked_refusal_mapping_is_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, p = plan(tmp, game='mia')
            result = Path(tmp)/'result.json'
            self.assertEqual(driver.main([str(path), str(result)]), 3)
            self.assertFalse(result.exists())
            config = Path(tmp)/'config.json'
            config.write_text(json.dumps(dict(contract=dict(on_refusal='blocked'))))
            os.environ['NEGAMIX_S0_CONFIG'] = str(config)
            try:
                self.assertEqual(driver.main([str(path), str(result)]), 0)
            finally:
                del os.environ['NEGAMIX_S0_CONFIG']
            report = json.loads(result.read_text())
            self.assertEqual((report['backend'], report['status'], report['request_id']),
                             ('none', 'Blocked', driver.identifier(p)))


@unittest.skipUnless(CONTROLLER, 'needs the controller checkout (LP13 chart and checkpoint format)')
class ExtensionGame(unittest.TestCase):
    def test_lp13_runs_through_the_extension_engine(self):
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)/'ws'
            (ws/'ck').mkdir(parents=True)
            subprocess.run([sys.executable, '-I', '-c', LP13_CHECKPOINT, str(Path(CONTROLLER)/'training'),
                            str(ws/'ck'/'lp13.pt.gz')], check=True, capture_output=True)
            h = hashlib.sha256((ws/'ck'/'lp13.pt.gz').read_bytes()).hexdigest()
            p = dict(game='lp13', parent='0'*64, target=1., s8_revision=head, workspace=str(ws), seats=2,
                     seeds=[0, 42], window=1, checkpoints={s: dict(path='ck/lp13.pt.gz', sha256=h) for s in ('0', '42')})
            (Path(tmp)/'plan.json').write_text(json.dumps(p))
            try:
                result = driver.run(Path(tmp)/'plan.json', Path(tmp)/'result.json')
            except driver.Refusal as error:
                if 'differ from' in str(error):
                    self.skipTest(f'working tree is not at a committed extension revision: {error}')
                raise
        self.assertEqual(result['engine']['search_module'], 'negamix_search_ext')
        self.assertEqual(result['engine']['extension']['core_cpp_tree'],
                         subprocess.run(['git', '-C', str(ROOT), 'rev-parse', f'{driver.ENGINE_REF}:cpp'],
                                        capture_output=True, text=True).stdout.strip())
        for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs'):
            self.assertLessEqual(result['parity'][k], 1e-8)
        self.assertEqual(len(result['trials']['0']), 2)
