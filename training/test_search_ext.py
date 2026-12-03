# SPDX-License-Identifier: BSL-1.0
"""Extension search binding (cpp-ext, generated from the pinned search_module.cpp): LP13 through the native search.

  * patch safety: for a pinned game (Leduc) the extension binding reproduces the pinned binding bitwise (nested search,
    exact local solves and checks);
  * LP13 frontier identity: with the frontier valued by a fixed profile, prefix counterfactual values at the round
    horizon and at a grown (unbalanced) horizon equal history brute force (`negamix_ext_cpp`);
  * LP13 exact local acceptance: a fixed-rule corrective solve at a round-2 boundary state reaches the tolerance and
    its stored gap equals an independent re-check; best responses of the stitched profile agree between the search
    module and the extension game module.
Deterministic, seconds.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

from native_search import load

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_ext_cpp as ext
    import negamix_search_ext as sx
except ImportError:
    ext = sx = None


def dirichlet(counts, width, seed):
    g = np.random.default_rng(seed)
    p = np.zeros((len(counts), width))
    for i, c in enumerate(counts):
        p[i, :c] = g.dirichlet(np.ones(c))
    return p


@unittest.skipIf(sx is None, 'build cpp-ext first')
class SearchExtension(unittest.TestCase):
    def test_pinned_games_are_reproduced_bitwise(self):
        try:
            ns = load()
        except ImportError:
            self.skipTest('the pinned negamix_search is not built here')
        out = []
        for module in (ns, sx):
            s = module.Search('leduc', 'materialized', 'round', 'nested', nested_iterations=64,
                              adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2, commitments=True))
            s.advance(4)
            loc = module.Local('leduc', 'd2')
            r = loc.solve(8, np.array([1., .5, .2]), np.array([.3, 1., .7]), 64, 1e-3, 16)
            out.append((s.stitch_accumulated(), s.state()['regret'], r['policy'], r['gap']))
        for a, b in zip(*out):
            self.assertTrue(np.array_equal(a, b))

    def test_lp13_frontier_values_equal_brute_force(self):
        game = ext.Game('lp13', 'materialized')
        info = game.info()
        p = dirichlet(info['counts'], info['width'], 4)
        brute = [game.brute_counterfactual_values(p, s) for s in (0, 1)]
        horizons = ['round']
        first = sx.Search('lp13', 'procedural', 'round', 'profile', blueprint=p)
        cut = [int(b['observation']) for b in first.info()['boundary']]
        horizons.append(list(sx.deepen_at('lp13', cut, cut[0])))
        for h in horizons:
            s = sx.Search('lp13', 'procedural', h, 'profile', blueprint=p)
            active = np.asarray(s.info()['active'], bool)
            self.assertGreater(active.sum(), 0)
            for seat in (0, 1):
                root, q = s.seat_backup(p, seat)
                self.assertLess(np.abs(q[active] - brute[seat][active]).max(), 1e-12)
                self.assertAlmostEqual(root, game.seat_values(p, seat)[0], delta=1e-12)

    def test_lp13_exact_local_acceptance_and_deployment(self):
        loc = sx.Local('lp13', 'round')
        state = loc.rows()[0]
        o = state['observation']
        b = {x['observation']: x for x in sx.Search('lp13', 'procedural', 'round', 'profile',
                                                    blueprint=dirichlet(ext.Game('lp13').info()['counts'], 3, 0))
             .info()['boundary']}[o]
        g = np.random.default_rng(5)
        r0, r1 = g.random(b['types'][0]) + .1, g.random(b['types'][1]) + .1
        sol = loc.solve(o, r0, r1, 256, 1e-3, 16)
        self.assertLessEqual(sol['gap'], 1e-3)
        self.assertAlmostEqual(loc.check(o, r0, r1, sol['policy'])['gap'], sol['gap'], delta=1e-12)
        s = sx.Search('lp13', 'materialized', 'round', 'nested', nested_iterations=32,
                      adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2, commitments=True))
        s.advance(2)
        p = s.stitch_accumulated()
        np.testing.assert_allclose(sx.best_responses('lp13', p), ext.Game('lp13', 'materialized').best_responses(p),
                                   rtol=0, atol=1e-12)
        self.assertAlmostEqual(sx.exploit('lp13', p), ext.Game('lp13', 'materialized').exploit(p), delta=1e-12)


if __name__ == '__main__':
    unittest.main()
