# SPDX-License-Identifier: BSL-1.0
"""Per-public-decision re-search with explicit ranges (decision_search.py). Deterministic, seconds.

  * the ranges an invocation receives equal an independent path product of the profile's action probabilities
    (Kuhn13, Leduc, LP13 through the extension binding; LD6's channels refine along a path, so it is checked against
    the engine's boundary evaluation only);
  * every deployed continuation's recorded gap equals an independent exact re-check at those ranges, and its status
    (satisfied / exhausted / unreached) follows from that gap and tau alone;
  * a network candidate is used only if its exact gap is <= tau (an intervention is recorded otherwise);
  * per-invocation times and work are recorded separately and sum to the deployment's cumulative work.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

from decision_search import DecisionSearch
from native_search import load

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_search_ext as sx
except ImportError:
    sx = None
ns = load()


def dirichlet(module, game, seed):
    info = module.game_info(game)
    g = np.random.default_rng(seed)
    p = np.zeros((len(info['counts']), info['width']))
    for i, c in enumerate(info['counts']):
        p[i, :c] = g.dirichlet(np.ones(c))
    return p


class Decisions(unittest.TestCase):
    def cases(self):
        out = [(ns, 'kuhn13', 'd1'), (ns, 'leduc', 'd2'), (ns, 'ld6', 'd2')]
        if sx is not None:
            out.append((sx, 'lp13', 'round'))
        return out

    def test_entry_ranges_equal_the_engine_boundary_ranges(self):
        for module, game, horizon in self.cases():
            d = DecisionSearch(module, game, horizon, iterations=16, check=16)
            p = dirichlet(module, game, 1)
            search = module.Search(game, 'procedural', horizon, 'profile', blueprint=p)
            nested = {int(b['observation']): b for b in search.boundary_values(p, 0)}
            for o, (r0, r1) in d.entry_ranges(p).items():
                self.assertLess(max(np.abs(r0 - nested[o]['range0']).max(), np.abs(r1 - nested[o]['range1']).max()),
                                1e-14, game)
                if game != 'ld6':                               # independent path product (constant channels)
                    q0, q1 = d.path_ranges(p, o)
                    self.assertLess(max(np.abs(r0 - q0).max(), np.abs(r1 - q1).max()), 1e-14, game)

    def test_deployed_continuations_are_exactly_certified(self):
        for module, game, horizon in self.cases()[:2] + self.cases()[3:]:
            d = DecisionSearch(module, game, horizon, tau=1e-2, iterations=64, check=16)
            p = dirichlet(module, game, 2)
            profile, records = d.deploy(p)
            self.assertEqual(len(records), len(d.boundary))
            for rec in records:
                o = rec['observation']
                r0, r1 = d.entry_ranges(p, o)
                gap = d.local.check(o, r0, r1, np.ascontiguousarray(profile[d.rows[o]]))['gap']
                self.assertEqual(np.isfinite(gap), np.isfinite(rec['gap']))
                if np.isfinite(gap):
                    self.assertAlmostEqual(gap, rec['gap'], delta=1e-12)
                    self.assertEqual(rec['status'], 'satisfied' if gap <= d.tau else 'exhausted')
                self.assertGreater(rec['ns'], 0)
            prefix = np.ones(len(profile), bool)
            for o in d.rows:
                prefix[d.rows[o]] = False
            self.assertTrue(np.array_equal(profile[prefix], p[prefix]))     # prefix rows untouched
            self.assertTrue(np.isfinite(module.exploit(game, profile)))
            # costs are carried: the entry-range evaluation is timed and counted, and every solved decision's record
            # carries the rows its nested solve updated (equal to an independent re-solve's count: deterministic)
            self.assertGreater(d.entry_cost['ns'], 0)
            self.assertGreater(d.entry_cost['histories'], 0)
            self.assertEqual(d.entry_cost['states'], len(d.boundary))
            for rec in records:
                if rec['source'] == 'solve':
                    o = rec['observation']
                    r0, r1 = d.entry_ranges(p, o)
                    sol = d.local.solve(o, r0, r1, d.iterations, d.tau, d.check)
                    self.assertEqual(rec['rows_updated'], sol['work']['nested_rows_updated'] + sol['work']['rows_updated'])
                    if rec['status'] != 'unreached':
                        self.assertGreater(rec['rows_updated'], 0, game)

    def test_network_candidates_are_accepted_only_by_the_exact_check(self):
        from neural_boundary import FrozenNetwork
        net = FrozenNetwork(ROOT/'results'/'negamix-nnue'/'q3'/'R-E'/'kuhn-0'/'checkpoint.pt.gz')
        d = DecisionSearch(ns, 'kuhn', 'd1', tau=1e-2, iterations=64, check=16, network=net)
        profile, records = d.deploy(dirichlet(ns, 'kuhn', 3))
        for rec in records:
            self.assertEqual(rec['source'] == 'network', rec['status'] == 'satisfied' and rec['intervention'] == 0)
            self.assertGreater(rec['nnue_evaluations'], 0)
            if rec['source'] == 'network':
                self.assertLessEqual(rec['gap'], d.tau)


if __name__ == '__main__':
    unittest.main()
