"""SoG training-query and actor bridge parity. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from sog_native_frontier import NativeFrontierSoG
from sog_nnue_training import Actor, LeducNNUEInputs
from test_sog_procedural import agents


class QueryParity(unittest.TestCase):
    def test_pdcfr_query_and_handoff(self):
        old, ref, mapping, _ = agents()
        x = LeducNNUEInputs(old.chart)
        actor = Actor(old.chart, NativeFrontierSoG(ref.chart, ref.model), x.forests, x.histories, mapping)
        for hero in (0, 1):
            o = old.chart.first
            reach = np.ones((len(old.chart.roots[o]), 2))
            cap = None
            for index in (0, 42):
                a = old.solve(o, reach, cap, hero, 33, index, record=True)
                b = actor.solve(o, reach, cap, hero, 33, index, record=True)
                for k in (0, 4, 6, 7, 8, 9, 11, 12):
                    np.testing.assert_array_equal(a[k], b[k])
                child = old.chart.following[o][0]
                reach, cap = old.handoff(a, child, hero)
                other_reach, other_cap = actor.handoff(b, child, hero)
                np.testing.assert_array_equal(reach, other_reach)
                np.testing.assert_array_equal(cap, other_cap)
                o = child


if __name__ == '__main__':
    unittest.main()
