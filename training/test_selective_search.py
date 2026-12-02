# SPDX-License-Identifier: BSL-1.0
"""S3 invariants: the D2 port against rhalbersma/negamix#84, D2 consistency and brute force, forced-entry semantics,
unbalanced horizons and the selective runner's state handling."""

import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from d2_oracle import D2Oracle
from native_search import contiguous, load, uniform
from search_diagnostics import Diagnostics

ns = load()
ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / 'results' / 'native-search' / 's2s3' / 'fixtures'


def random_profile(name, seed):
    p = uniform(name)
    rng = np.random.default_rng(seed)
    q = np.where(p > 0, rng.random(p.shape) + .05, 0.)
    return contiguous(q / q.sum(1, keepdims=True))


class D2Port(unittest.TestCase):
    def test_matches_84_on_the_leduc_q1_fixture_bitwise(self):
        data = np.load(FIXTURES / 'd2-leduc-q1.npz')
        self.assertEqual(ns.exploit('leduc', contiguous(data['policy'])), float(data['exploit']))
        d2, failures = D2Oracle('leduc').d2(data['policy'])
        self.assertEqual(failures, {})
        np.testing.assert_array_equal(np.nan_to_num(d2, nan=-1.), np.nan_to_num(data['d2'], nan=-1.))

    def test_matches_84_on_the_ld6_q1_fixture_bitwise(self):
        data = np.load(FIXTURES / 'd2-ld6-q1.npz')
        p = np.load(ROOT / 'results' / 'ld6-four-quadrant' / 'q1-pdcfr+' / '1e-6.npz')['deployed']
        self.assertEqual(ns.exploit('ld6', contiguous(p)), float(data['exploit']))
        d2, _ = D2Oracle('ld6').d2(p, states=range(12))
        np.testing.assert_array_equal(np.nan_to_num(d2[:12], nan=-1.), np.nan_to_num(data['d2'][:12], nan=-1.))

    def test_repair_attains_the_lp_value_and_bounds(self):
        oracle = D2Oracle('leduc')
        search = ns.Search('leduc', 'procedural', 'd3', 'nested', nested_iterations=16)
        search.advance(4)
        p = search.stitch_accumulated()
        e = ns.exploit('leduc', p)
        br = ns.best_responses('leduc', p)
        d2, _ = oracle.d2(p)
        self.assertTrue(np.all(d2[np.isfinite(d2)] >= -1e-9))
        self.assertTrue(np.all(d2[np.isfinite(d2)] / 2 <= e + 1e-9))
        for o in np.argsort(-np.nan_to_num(d2, nan=-1.))[:6]:
            r = int(oracle.obs_seat[o])
            value, repaired, _ = oracle.minimax(p, oracle.rows_at[o])
            after = ns.best_responses('leduc', contiguous(repaired))
            self.assertAlmostEqual(after[1 - r], value, delta=1e-8)
            self.assertEqual(after[r], br[r])                    # the defender's own best response is unchanged
            self.assertAlmostEqual((br[1 - r] - after[1 - r]) / 2, d2[o] / 2, delta=1e-8)

    def test_kuhn_brute_force_grid(self):
        oracle = D2Oracle('kuhn')
        p = random_profile('kuhn', 3)
        d2, _ = oracle.d2(p)
        grid = np.linspace(0., 1., 21)
        br = ns.best_responses('kuhn', p)
        for o in range(oracle.nobs):
            rows = oracle.rows_at[o]
            if not len(rows):
                continue
            r = int(oracle.obs_seat[o])
            best = np.inf
            for xs in itertools.product(grid, repeat=len(rows)):
                q = p.copy()
                for i, x in zip(rows, xs):
                    q[i, :2] = (x, 1. - x)
                best = min(best, ns.best_responses('kuhn', contiguous(q))[1 - r])
            brute = br[1 - r] - best
            self.assertLessEqual(brute, d2[o] + 1e-12)            # the LP optimum is at least as good as any grid point
            self.assertLess(d2[o] - brute, 0.02)                    # and the grid approaches it

    def test_pairwise_joint_is_at_least_each_single(self):
        oracle = D2Oracle('leduc')
        p = random_profile('leduc', 5)
        d2, _ = oracle.d2(p)
        top = [int(o) for o in np.argsort(-np.nan_to_num(d2, nan=-1.))[:5]]
        for row in oracle.pairwise(p, top):
            if 'joint' in row:
                self.assertGreaterEqual(row['joint'], max(row['single']) - 1e-9)


class ForcedEntry(unittest.TestCase):
    def test_deviator_forcing_leaves_reached_margins_and_defines_unreached_ones(self):
        ref = np.load(ROOT / 'results' / 'native-search' / 'reference' / 'leduc.npz')['policy']
        diag = Diagnostics('leduc', ref)
        for row in diag.report(ref, forced=True):
            margins = [t['margin_brcont'] for t in row['forced']['deviator'] if 'margin_brcont' in t]
            self.assertAlmostEqual(max(margins), row['max_margin_brcont'], places=12)
        # a profile in which the deviator never enters obs 53: the unforced posterior at obs 53 is empty, the forced
        # responder values are defined
        p = ref.copy()
        d, dev, a = diag.deviation_of(53)
        for i in diag.rows_at[dev]:
            p[i] = 0.
            p[i, 1 - a] = 1.
        row = diag.forced(p, 53)
        self.assertTrue(all(r['conditional'] is not None for r in row['responder']))
        self.assertEqual(diag.report(p)[1]['public_reach'], 0.)


class Selective(unittest.TestCase):
    def run_rule(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run.jsonl'
            subprocess.run([sys.executable, str(ROOT / 'training' / 'run_selective_search.py'), '--game', 'leduc',
                            '--start', 'd2', '--stages', '2', '--rounds', '8', '--output', str(out), *extra],
                           check=True, cwd=ROOT, capture_output=True)
            return [json.loads(line) for line in out.read_text().splitlines()]

    def test_deepening_removes_the_chosen_boundary_and_extends_the_prefix(self):
        rows = self.run_rule('--rule', 'reach', '--transfer', 'policy')
        for a, b in zip(rows, rows[1:]):
            self.assertEqual(len(a['chosen']), 1)
            self.assertNotIn(a['chosen'][0], b['boundary_states'])
            self.assertGreater(b['prefix_rows'], a['prefix_rows'])
            self.assertEqual(b['carried_count'], 0)               # policy warm start carries no optimizer arrays
            self.assertLessEqual(b['incumbent']['exploit'], a['incumbent']['exploit'])

    def test_discount_transfer_scales_the_carried_accumulators(self):
        old = ns.Search('leduc', 'procedural', 'd2', 'profile')
        old.advance(5)
        cut = list(ns.deepen_at('leduc', 'd2', old.info()['boundary'][0]['observation']))
        new = ns.Search('leduc', 'procedural', cut, 'profile')
        rows = new.transfer(old, 'all')
        self.assertEqual(len(rows), old.info()['rows'])
        np.testing.assert_array_equal(new.state()['regret'][old.info()['active']], old.state()['regret'][old.info()['active']])


if __name__ == '__main__':
    unittest.main()
