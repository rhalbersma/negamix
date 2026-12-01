"""Equivalent exhaustive graph adapters for Q3-C and Q4. BSL-1.0."""

from types import SimpleNamespace

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from cfr_optimizer import SCHEDULES, advance, apply_seat
from four_quadrant_cfr import Kuhn13Procedural, exploit, procedural_round
from generic_neural_tree import evaluate, forward, realization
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
        self.counts = self.game.game.counts

    def advance(self, state, start, end, observe=None):
        strategic = SCHEDULES['pdcfr+']
        tree = self.game.tree
        if observe is None:
            advance(state, tree, strategic, start, end)
            return
        for t in range(start + 1, end + 1):
            for seat in (0, 1):
                reach = forward(state[0], tree)
                q, root_value = evaluate(state[0], reach, tree, seat)
                weighted = realization(state[0], reach, tree)
                apply_seat(*state, q, weighted, tree[-3], tree[-2], seat,
                           strategic.kind, strategic.alpha, strategic.beta, strategic.gamma,
                           strategic.damping, t, t)
                observe(t, seat, root_value, q, weighted, state)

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
        self.counts = self.game.game.counts
        self.permutation = None if np.array_equal(mapping, np.arange(len(mapping))) else mapping
        self.inverse = None if self.permutation is None else np.argsort(mapping)

    def advance(self, state, start, end, observe=None):
        def in_public_order(t, seat, root, q, weighted, arrays):
            m = self.permutation
            observe(t, seat, root, q[m], weighted[m], tuple(x[m] for x in arrays))

        callback = in_public_order if observe is not None and self.permutation is not None else observe
        if self.permutation is None:
            native = state
        else:
            native = tuple(x[self.inverse] for x in state)
        for t in range(start + 1, end + 1):
            procedural_round(self.graph, native, SCHEDULES['pdcfr+'], t, callback)
        if self.permutation is not None:
            for dst, src in zip(state, native):
                dst[:] = src[self.permutation]

    def exploit(self, p):
        return max(0., float(self.best_responses(p).sum()) / 2.)

    def best_responses(self, p):
        # Match the array oracle's terminal traversal, product parenthesization
        # and reverse information-set reduction, without storing histories.
        graph = self.graph
        native_to_public = self.inverse
        values = np.zeros(2)
        rewards = np.zeros_like(p)

        def visit(ctx, reach):
            actor = ctx.state.actor
            if actor == -1:
                payoff = ctx.state.payoff / graph.rules.units
                for seat, (info, action) in enumerate(ctx.sequence):
                    contribution = (1 - 2*seat) * ctx.chance * reach[1-seat] * payoff
                    if info < 0:
                        values[seat] += contribution
                    else:
                        row = info if native_to_public is None else native_to_public[info]
                        rewards[row, action] += contribution
                return
            row = graph.info(ctx) if actor >= 0 else -1
            if actor >= 0 and native_to_public is not None:
                row = native_to_public[row]
            for action, child in enumerate(graph.children(ctx)):
                if actor >= 0:
                    mass = reach[actor] * p[row, action]
                    child_reach = (mass, reach[1]) if actor == 0 else (reach[0], mass)
                else:
                    child_reach = reach
                visit(child, child_reach)

        visit(graph.root, (1., 1.))
        for row in range(len(self.counts) - 1, -1, -1):
            seat = self.game.game.seats[row]
            value = max(rewards[row, :self.counts[row]])
            index = row if self.permutation is None else self.permutation[row]
            parent, action = graph.parent_seq[index]
            if parent < 0:
                values[seat] += value
            else:
                mapped = parent if native_to_public is None else native_to_public[parent]
                rewards[mapped, action] += value
        return values

    @property
    def generated_edges(self):
        return self.graph.generated_edges - self.discovery_edges
