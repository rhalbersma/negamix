"""Exact active-frontier and continual-resolving parity. SPDX-License-Identifier: BSL-1.0."""

from functools import wraps
import unittest

import numpy as np

from sog_native_frontier import NativeFrontierSoG
from test_sog_procedural import agents


def record(agent, trace):
    phase = agent._phase

    @wraps(phase)
    def capture(*args):
        q, mass, own, values, terms = out = phase(*args)
        trace.append((q.copy(), mass.copy(), own.copy(), values.copy(), dict(terms), args[3].copy()))
        return out

    return capture


class NativeFrontierParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.materialized, cls.python, cls.mapping, _ = agents()

    def test_strategic_iterates_with_public_gadget(self):
        ref = self.python
        native = NativeFrontierSoG(ref.chart, ref.model)
        for o in (ref.chart.first, ref.chart.following[ref.chart.first][0]):
            roots = ref.chart.game.forest(o).roots
            for hero in (0, 1):
                for seed in (0, 42):
                    with self.subTest(o=o, hero=hero, seed=seed):
                        base = np.ones((len(roots), 2))
                        cap = None
                        if o != ref.chart.first:
                            cap = np.asarray([.02, -.01, .04])
                            base = np.asarray([[.2, .5], [0., .3], [1., .9]])[
                                np.asarray([r.state.cards for r in roots]), [0, 1]]
                        traces = [], []
                        for agent, trace in zip((ref, native), traces):
                            agent._phase = record(agent, trace)
                        try:
                            a = ref.solve(roots, base, cap, hero, 33, seed)
                            b = native.solve(roots, base, cap, hero, 33, seed)
                        finally:
                            for agent in (ref, native):
                                del agent._phase
                        for x, y in zip(*traces, strict=True):
                            for p, q in zip(x, y, strict=True):
                                np.testing.assert_array_equal(p, q)
                        np.testing.assert_array_equal(a.expanded, b.expanded)
                        np.testing.assert_array_equal(a.policy, b.policy)
                        self.assertEqual(a.cap_terms, b.cap_terms)
                        self.assertEqual(a.work, b.work)
                        for path, (_, reach) in a.reached.items():
                            np.testing.assert_array_equal(reach, b.reached[path][1])
                            np.testing.assert_array_equal(a.values[path], b.values[path])

    def test_continual_resolving(self):
        ref = self.python
        native = NativeFrontierSoG(ref.chart, ref.model)
        for seed in (0, 42):
            a, work = ref.evaluate(17, seed)
            b, other = native.evaluate(17, seed)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(work, other)
            self.assertEqual(self.materialized.chart.score(a[self.mapping]),
                             self.materialized.chart.score(b[self.mapping]))


if __name__ == '__main__':
    unittest.main()
