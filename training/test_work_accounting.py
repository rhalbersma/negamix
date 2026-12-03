# SPDX-License-Identifier: BSL-1.0
"""S8b instrumentation: work decomposition identities, error-source separation, matched comparisons (no campaign).
Kuhn13 and Leduc, a few configurations, seconds."""

import unittest

import numpy as np

from work_accounting import account, exploit_at, pareto, work_at


class Accounting(unittest.TestCase):
    def test_decomposition_identities(self):
        for game, horizon in (('kuhn13', 'd1'), ('leduc', 'd2'), ('kuhn13', 'full')):
            r = account(game, horizon, 32, 16)
            w = r['work']
            self.assertEqual(w['total'], sum(v for k, v in w.items() if k != 'total'))
            self.assertTrue(all(v >= 0 for v in w.values()))
            e = r['errors']
            self.assertAlmostEqual(e['deployment'], e['deployed'] - e['outer'], delta=1e-15)
            self.assertEqual(e['leaf'], 0.)
            if horizon == 'full':
                self.assertEqual((w['local'], r['evaluations'], e['deployment']), (0, 0, 0.))
            else:
                self.assertGreater(w['local'], 0)
                self.assertEqual(r['outer_resolves_exhausted'], 0)

    def test_depth_and_iterations_are_independent_resources(self):
        rows = {(h, it): account('leduc', h, it, 8, tau=0.) for h in ('d2', 'd4') for it in (16, 64)}
        for h in ('d2', 'd4'):          # more local iterations: more local work at the same depth
            self.assertGreater(rows[h, 64]['work']['local'], rows[h, 16]['work']['local'])
        for it in (16, 64):             # deeper horizon: more prefix work at the same local iterations
            self.assertGreater(rows['d4', it]['work']['prefix'], rows['d2', it]['work']['prefix'])
        points = [(r['work']['total'], r['errors']['deployed']) for r in rows.values()]
        front = pareto(points)
        self.assertTrue(all(any(fw <= w and fe <= e for fw, fe in front) for w, e in points))

    def test_matched_comparisons(self):
        points = [(10, .5), (20, .2), (15, .4), (40, .1), (30, .3)]
        self.assertEqual(pareto(points), [(10, .5), (15, .4), (20, .2), (40, .1)])
        self.assertEqual(work_at(points, .25), 20)
        self.assertIsNone(work_at(points, .05))
        self.assertEqual(exploit_at(points, 32), .2)
        self.assertIsNone(exploit_at(points, 5))


if __name__ == '__main__':
    unittest.main()
