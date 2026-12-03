# SPDX-License-Identifier: BSL-1.0
"""Engine extension (cpp-ext, new pin): LP13 rules. Independent procedural parity tests, deterministic, seconds.

  * control: LeducRanks<3> equals the pinned games::Leduc (structure exactly; seat values and exploitability to 1e-15);
  * LP13 procedural = materialized (seat values, best responses, PDCFR+ advance) and = history brute force;
  * LP13 chart identity with the controller's reference implementation (generic_leduc_games.leduc(13), read-only via
    `s0_export.py --chart`): rows, ranks, counts, seats, public parents, and exact exploitability of three
    deterministic profiles (payoffs, chance and units). Skipped without NEGAMIX_CONTROLLER_ROOT.

Build: cmake -S cpp-ext -B cpp-ext/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp-ext/build
"""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_ext_cpp as ext
except ImportError:
    ext = None
CONTROLLER = os.environ.get('NEGAMIX_CONTROLLER_ROOT')


def dirichlet(info, seed):
    g = np.random.default_rng(seed)
    p = np.zeros((len(info['counts']), info['width']))
    for i, c in enumerate(info['counts']):
        p[i, :c] = g.dirichlet(np.ones(c))
    return p


def public_parents(paths):
    """(parent decision observation, action slot) of every observation from its public path, or (-1, -1)."""
    index = {tuple(p): o for o, p in enumerate(paths)}
    out = np.full((len(paths), 2), -1)
    for o, p in enumerate(paths):
        p = tuple(p)
        for cut in range(len(p) - 1, -1, -1):
            if p[:cut] in index:
                out[o] = (index[p[:cut]], p[cut])
                break
    return out


@unittest.skipIf(ext is None, 'build cpp-ext first')
class LeducRanks(unittest.TestCase):
    def test_three_ranks_reproduce_the_pinned_leduc(self):
        a, b = ext.Game('leduc', 'materialized'), ext.Game('lp3-ranks', 'materialized')
        ia, ib = a.info(), b.info()
        for k in ('groups', 'parents', 'counts', 'seats', 'occurrences'):
            self.assertTrue(np.array_equal(ia[k], ib[k]), k)
        self.assertEqual(ia['paths'], ib['paths'])
        self.assertEqual(ia['units'], ib['units'])
        p = dirichlet(ia, 0)
        for s in (0, 1):
            ra, qa = a.seat_values(p, s)
            rb, qb = b.seat_values(p, s)
            self.assertLess(np.abs(qa - qb).max(), 1e-15)
            self.assertAlmostEqual(ra, rb, delta=1e-15)
        self.assertAlmostEqual(a.exploit(p), b.exploit(p), delta=1e-15)

    def test_lp13_procedural_materialized_and_brute_force(self):
        proc, mat = ext.Game('lp13', 'procedural'), ext.Game('lp13', 'materialized')
        info = mat.info()
        self.assertEqual((len(info['counts']), info['observations'], info['channels'], info['width']), (5148, 396, 13, 3))
        p = dirichlet(info, 1)
        for s in (0, 1):
            rp, qp = proc.seat_values(p, s)
            rm, qm = mat.seat_values(p, s)
            brute = mat.brute_counterfactual_values(p, s)
            self.assertLess(np.abs(qp - qm).max(), 1e-12)
            self.assertLess(np.abs(qm - brute).max(), 1e-12)
            self.assertAlmostEqual(rp, rm, delta=1e-12)
        self.assertTrue(np.allclose(proc.best_responses(p), mat.best_responses(p), rtol=0, atol=1e-12))
        states = []
        for g in (proc, mat):
            n, w = len(info['counts']), info['width']
            st = [np.zeros((n, w)) for _ in range(4)]
            for i, c in enumerate(info['counts']):
                st[0][i, :c] = 1./c
            g.advance(*st, 0, 4, 'pdcfr+')
            states.append(st)
        for x, y in zip(*states):
            self.assertLess(np.abs(x - y).max(), 1e-12)
        self.assertLess(mat.exploit(states[1][0]), mat.exploit(dirichlet(info, 2)))


@unittest.skipIf(ext is None or not CONTROLLER, 'needs cpp-ext and NEGAMIX_CONTROLLER_ROOT (read-only controller checkout)')
class ControllerChart(unittest.TestCase):
    def test_lp13_matches_the_controller_chart_and_units(self):
        import s0_verification as v
        with tempfile.TemporaryDirectory() as tmp:
            ref = v.chart(Path(CONTROLLER)/'training', 'lp13', tmp)
        g = ext.Game('lp13', 'materialized')
        info = g.info()
        self.assertTrue(np.array_equal(info['groups'][:, 0], ref['row_obs']))
        self.assertTrue(np.array_equal(info['groups'][:, 1], ref['row_rank']))
        self.assertTrue(np.array_equal(info['counts'], ref['counts']))
        self.assertTrue(np.array_equal(info['seats'], ref['seat'][ref['row_obs']]))
        self.assertTrue(np.array_equal(public_parents(info['paths']), ref['parent']))
        exploits = np.array([g.exploit(np.ascontiguousarray(p)) for p in ref['profiles']])
        self.assertLessEqual(np.abs(exploits - ref['exploits']).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
