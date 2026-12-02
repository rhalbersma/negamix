"""C++ public-frontier passes for the unchanged SoG controller. SPDX-License-Identifier: BSL-1.0."""

import numpy as np

from negamix_cpp import LeducFrontier
from sog_procedural import ProceduralSoG


class NativeFrontierSoG(ProceduralSoG):
    """Use the C++23 game rules for exact conditional values and reach aggregation."""

    def __init__(self, chart, model, **kwargs):
        super().__init__(chart, model, **kwargs)
        self.frontier = LeducFrontier()

    def _prepare(self, roots):
        self.frontier.set_roots([root.path for root in roots])

    def _phase(self, roots, entry, active, p, prior, root_obs, seat, hero, cap_weight, work, query):
        factors, queried = self.frontier.forward(entry, active, p)
        messages = self._boundary({o: factors[o] for o in np.flatnonzero(queried)}, prior, root_obs, query)
        leaf = np.zeros_like(factors)
        for o, value in messages.items():
            leaf[o] = value
        q, mass, own, values, terms, count = self.frontier.backward(leaf, hero, cap_weight)
        representatives = {row: reach for row, reach in enumerate(own)
                           if reach >= 0. and self.chart.seats[row] == seat}
        work.history_visits += 2*count
        work.boundary_queries += len(messages)
        return q, mass, representatives, values, terms
