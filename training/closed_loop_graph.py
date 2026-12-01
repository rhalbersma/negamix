"""Equivalent exhaustive graph adapters for Q3-C and Q4. BSL-1.0."""

from types import SimpleNamespace

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import Kuhn13Procedural, exploit, procedural_round
from negamix_b import PublicFeatures
from negamix_implicit import ImplicitGame


def write_public_chart(game, path):
    f = game.features
    np.savez_compressed(path, name=game.name, channels=game.channels, width=game.width,
                        groups=game.game.groups, counts=game.game.counts, seats=game.game.seats,
                        seat=game.seat, tokens=game.tokens, legal=game.legal,
                        indices=f.indices.numpy(), offsets=f.offsets.numpy(),
                        vs=f.valid_deals.numpy(), vocabulary_size=len(f.vocabulary))


class PublicChart:
    dense = Benchmark.dense
    rows = Benchmark.rows

    def __init__(self, path, name):
        with np.load(path) as data:
            if str(data['name']) != name:
                raise ValueError('public chart game differs')
            self.name = name
            self.channels, self.width = int(data['channels']), int(data['width'])
            self.game = SimpleNamespace(groups=data['groups'], counts=data['counts'], seats=data['seats'])
            self.row_obs, self.row_rank = self.game.groups.T
            self.seat, self.tokens, self.legal = data['seat'], data['tokens'], data['legal']
            self.features = PublicFeatures(torch.from_numpy(data['indices']),
                                           torch.from_numpy(data['offsets']), torch.from_numpy(data['vs']),
                                           torch.from_numpy(self.legal), tuple(range(int(data['vocabulary_size']))))


class MaterializedBackend:
    passes_per_round = 4
    passes_per_exploit = 3

    def __init__(self, name):
        self.game = Benchmark(name)
        self.topology_array_bytes = sum(x.nbytes for x in self.game.tree if isinstance(x, np.ndarray))
        self.discovery_edges = 0

    def advance(self, state, start, end):
        advance(state, self.game.tree, SCHEDULES['pdcfr+'], start, end)

    def exploit(self, p):
        return exploit(p, self.game.tree)

    @property
    def generated_edges(self):
        return 0


class ProceduralBackend:
    passes_per_round = 2
    passes_per_exploit = 1

    def __init__(self, name, chart_path):
        self.game = PublicChart(chart_path, name)
        self.graph = Kuhn13Procedural(name) if name == 'kuhn13' else ImplicitGame(name)
        self.discovery_edges = self.graph.generated_edges
        self.topology_array_bytes = 0
        mapping = np.array([self.graph.indices[tuple(row)] for row in self.game.game.groups])
        np.testing.assert_array_equal(np.sort(mapping), np.arange(len(self.graph.counts)))
        np.testing.assert_array_equal(self.graph.counts[mapping], self.game.game.counts)
        np.testing.assert_array_equal(self.graph.seats[mapping], self.game.game.seats)
        self.permutation = None if np.array_equal(mapping, np.arange(len(mapping))) else mapping
        self.inverse = None if self.permutation is None else np.argsort(mapping)

    def advance(self, state, start, end):
        if self.permutation is None:
            native = state
        else:
            native = tuple(x[self.inverse] for x in state)
        for t in range(start + 1, end + 1):
            procedural_round(self.graph, native, SCHEDULES['pdcfr+'], t)
        if self.permutation is not None:
            for dst, src in zip(state, native):
                dst[:] = src[self.permutation]

    def exploit(self, p):
        native = p if self.permutation is None else p[self.inverse]
        return max(0., float(self.graph.best_responses(native).sum()) / 2.)

    @property
    def generated_edges(self):
        return self.graph.generated_edges - self.discovery_edges
