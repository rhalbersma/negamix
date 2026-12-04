"""Five isolated RNG streams for the L-series pipeline. SPDX-License-Identifier: BSL-1.0.

Each actor spawns ``SeedSequence(entropy, spawn_key=(actor,))`` into the streams ``env``, ``iteration``,
``search``, ``replay`` and ``model`` (docs/l-series/pipeline-skeleton.md section 2). Every stream counts its
draws, so a test can show that a component touched only its own stream (invariant I1).
"""

import numpy as np

STREAMS = ('env', 'iteration', 'search', 'replay', 'model')


class CountingGenerator:
    """A ``numpy.random.Generator`` wrapper that records the number of calls."""

    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)
        self.draws = 0

    def __getattr__(self, name):
        method = getattr(self.generator, name)

        def counted(*args, **kwargs):
            self.draws += 1
            return method(*args, **kwargs)
        return counted


class Streams:
    def __init__(self, entropy, actor=0):
        self.entropy, self.actor = entropy, actor
        children = np.random.SeedSequence(entropy, spawn_key=(actor,)).spawn(len(STREAMS))
        self.streams = {name: CountingGenerator(child) for name, child in zip(STREAMS, children)}

    def __getitem__(self, name):
        return self.streams[name]

    def state(self):
        return {name: {'entropy': self.entropy, 'spawn_key': [self.actor, k], 'draws': s.draws}
                for k, (name, s) in enumerate(self.streams.items())}
