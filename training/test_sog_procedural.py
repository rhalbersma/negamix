"""Frozen active-tree and complete deployment comparison. SPDX-License-Identifier: BSL-1.0."""

from pathlib import Path
import gzip
import json
from time import perf_counter
import unittest

import numpy as np
import torch

from published_poker_tree import Leduc
from published_sog_leduc import StudentOfGames
from sog_procedural import ProceduralLeduc, ProceduralSoG
from sog_selfplay_leduc import CVPN


def align(a, b):
    mapping = np.array([b.game.indices[tuple(row)] for row in a.game.groups])
    np.testing.assert_array_equal(a.nodes, np.argsort(mapping)[b.rows])
    for old, new in zip(a.following, b.following, strict=True):
        assert tuple(new) == old
    paths = {}

    def visit(h, ctx):
        tree = a.game.data
        assert tree[1][h] == ctx.state.actor
        assert tree[3][h] == ctx.chance
        paths[ctx.path] = h
        if ctx.state.actor >= 0:
            assert mapping[tree[2][h]] == b.game.info(ctx)
        if ctx.state.actor == -1:
            assert tree[4][h] == ctx.state.payoff/b.game.rules.units
        else:
            for k, edge in enumerate(b.game.edges(ctx)):
                visit(tree[0][h, k], b.game.child(ctx, k, edge))

    visit(0, b.game.root)
    assert len(paths) == len(a.game.data[1])
    return mapping, paths


def agents():
    torch.set_num_threads(1)
    a, b = Leduc(), ProceduralLeduc()
    snapshot = Path('results/sog-strategic-optimizer/checkpoints/0/cvpn-512.pt.gz')
    with gzip.open(snapshot, 'rb') as ckpt:
        net = CVPN(len(a.nodes))
        net.load_state_dict(torch.load(ckpt, weights_only=False)['net'])
    weights = net.frozen()
    mapping, paths = align(a, b)
    return StudentOfGames(a, a.uniform, model=weights, optimizer='pdcfr+'), ProceduralSoG(b, weights), mapping, paths


def root_audit(a, b, mapping, paths, depth, seed, hero, budget):
    o = a.chart.first if depth == 0 else a.chart.following[a.chart.first][0]
    roots = b.chart.game.forest(o).roots
    entry = np.ones((len(roots), 2))
    cap = np.asarray([.02,-.01,.04]) if depth else None
    t = perf_counter()
    x = a.solve(o, entry, cap, hero, budget, seed, trace_allocation=True)
    mat_seconds = perf_counter()-t
    t = perf_counter()
    y = b.solve(roots, entry, cap, hero, budget, seed)
    proc_seconds = perf_counter()-t
    np.testing.assert_array_equal(x[13], y.expanded)
    np.testing.assert_array_equal(x[0], y.policy[mapping])
    for path, (_, reach) in y.reached.items():
        h = paths[path]
        np.testing.assert_array_equal(x[2][h], reach)
        if path in y.cap_terms:
            assert x[10][h] == y.cap_terms[path], (path, x[10][h], y.cap_terms[path])
        np.testing.assert_array_equal(x[1][:, h], y.values[path])
    assert x[3].sum() == len(y.reached)
    assert x[4] == y.work.history_visits
    assert x[6] == y.work.expansion_visits
    assert x[7] == y.work.boundary_queries
    return dict(local_depth=depth, seed=seed, hero=hero, simulations=budget,
                exact_policy=True, exact_expansion=True, exact_cfv=True,
                history_visits=x[4], expansion_visits=x[6], boundary_queries=x[7],
                materialized_seconds=mat_seconds, procedural_seconds=proc_seconds,
                materialized_layout_bytes=a.chart.structure_bytes,
                procedural_static_history_bytes=b.chart.static_history_bytes)


class ProceduralParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.mapping, cls.paths = agents()

    def test_local_phases_include_gadget_and_both_seats(self):
        for depth in (0, 1):
            for hero in (0, 1):
                for seed in (0, 42):
                    with self.subTest(depth=depth, hero=hero, seed=seed):
                        root_audit(self.a, self.b, self.mapping, self.paths, depth, seed, hero, 16)

    def test_complete_continual_resolving(self):
        for seed in (0, 42):
            a, work = self.a.evaluate(5, seed)
            b, other = self.b.evaluate(5, seed)
            np.testing.assert_array_equal(a, b[self.mapping])
            self.assertEqual(self.a.chart.score(a), self.a.chart.score(b[self.mapping]))
            self.assertEqual(work.resolves, other.resolves)


if __name__ == '__main__':
    unittest.main()
