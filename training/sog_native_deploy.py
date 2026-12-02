"""A single call deploys both seats through the C++ SoG controller. SPDX-License-Identifier: BSL-1.0."""

from types import SimpleNamespace

import numpy as np

from negamix_cpp import LeducSoG


class NativeSoG:
    def __init__(self, network, *, learned=False, context=""):
        self.network = network
        self.learned = learned
        self.context = context
        self.solver = LeducSoG()

    def evaluate(self, budget, seed, *, record=False):
        # Supply the established resolver seed streams in bulk. C++ consumes a
        # seed only when the corresponding public resolve actually runs.
        streams = [np.random.default_rng(np.random.SeedSequence((seed, hero))).integers(
            2**30, size=self.solver.observations).tolist() for hero in (0, 1)] if budget else [[], []]
        policy, work, trace = self.solver.evaluate(self.network, budget, streams, record, self.learned, self.context)
        if record:
            return policy, SimpleNamespace(**work), trace
        return policy, SimpleNamespace(**work)

    def resolve(self, roots, entry, cap, hero, budget, seed, *, record=False):
        cap = None if cap is None else cap.tolist()
        return self.solver.resolve(self.network, [root.path for root in roots], entry.tolist(),
                                   cap, hero, budget, seed, record)
