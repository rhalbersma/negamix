"""Exact parity of C++ strategic state and PUCT growth. SPDX-License-Identifier: BSL-1.0."""

from functools import wraps
import unittest

import numpy as np

from sog_native_controller import CompiledSoG
from sog_native_frontier import NativeFrontierSoG
from test_sog_procedural import agents


def capture(agent, method, trace):
    update = getattr(agent, method)

    @wraps(update)
    def wrapped(*args):
        outcome = update(*args)
        if method == '_advance':
            trace.append(tuple(x.copy() for x in args[5:8]))
        else:
            trace.append(outcome)
        return outcome
    setattr(agent, method, wrapped)


class CompiledController(unittest.TestCase):
    def test_strategic_state_and_growth(self):
        _, old, _, _ = agents()
        reference = NativeFrontierSoG(old.chart, old.model)
        candidate = CompiledSoG(old.chart, old.model)
        for o in (old.chart.first, old.chart.following[old.chart.first][0]):
            roots = old.chart.game.forest(o).roots
            for hero in (0, 1):
                state_traces, growth_traces = ([], []), ([], [])
                for agent, state, growth in zip((reference, candidate), state_traces, growth_traces, strict=True):
                    capture(agent, '_advance', state)
                    capture(agent, '_grow', growth)
                cap = None if o == old.chart.first else np.array([.02, -.01, .04])
                try:
                    a = reference.solve(roots, np.ones((len(roots), 2)), cap, hero, 33, 42)
                    b = candidate.solve(roots, np.ones((len(roots), 2)), cap, hero, 33, 42)
                finally:
                    for agent in (reference, candidate):
                        del agent._advance, agent._grow
                np.testing.assert_array_equal(a.policy, b.policy)
                self.assertEqual(a.work, b.work)
                self.assertEqual(a.cap_terms, b.cap_terms)
                self.assertEqual(*growth_traces)
                for x, y in zip(*state_traces, strict=True):
                    for left, right in zip(x, y, strict=True):
                        np.testing.assert_array_equal(left.view(np.uint64), right.view(np.uint64))

    def test_full_policy(self):
        _, old, _, _ = agents()
        reference = NativeFrontierSoG(old.chart, old.model)
        candidate = CompiledSoG(old.chart, old.model)
        a, wa = reference.evaluate(17, 0)
        b, wb = candidate.evaluate(17, 0)
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))
        self.assertEqual(wa, wb)


if __name__ == '__main__':
    unittest.main()
