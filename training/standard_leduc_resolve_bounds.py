"""Audit cutoff certificates using three basis probes per leaf. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path

import numpy as np

from standard_leduc_resolve import Boundary, Resolver, TOLERANCE, cutoff_upper_bound, gadget
from standard_leduc_search_experiment import evaluate_policy, read_checkpoint
from standard_leduc_spectral import behavior, solve
from standard_neural_capacity import Features
from strategic_acceleration import GameChart


def audit_bounds(resolver, blueprint, name):
    game = resolver.game
    cases = []
    for hero in (0, 1):
        reach, cbvs = resolver.trace(blueprint, 0, hero, np.ones(3))
        coefficients = np.zeros((game.N, 3, 3))
        for h in game.ids:
            for rank, basis in enumerate(np.eye(3)):
                coefficients[h, :, rank] = resolver.trace(blueprint, h, hero, basis)[1][h]
        for depth in (1, 2):
            nodes, kinds, sizes = resolver.layouts[depth]
            for i, root in enumerate(game.ids[1:], 1):
                if not reach[root].any():
                    continue
                editable = resolver.editable(root, hero, depth)
                if not editable.any():
                    continue
                n = sizes[i]
                kept, codes = nodes[i, :n], kinds[i, :n]
                boundary = Boundary(reach[root], cbvs[root])
                limit = ('blueprint', 'lp', 'cfr+8', 'cfr+128')
                candidates = [blueprint, resolver.exact(blueprint, root, hero, boundary, editable)]
                for iterations in (8, 128):
                    candidates.append(gadget(blueprint, resolver.chart.neutral_tree,
                                             resolver.children, resolver.counts, resolver.owners,
                                             resolver.term, resolver.subtrees[root], hero,
                                             boundary.reach, boundary.cap, editable, iterations, True))
                for label, p in zip(limit, candidates):
                    assert np.array_equal(p[~editable], blueprint[~editable])
                    upper = cutoff_upper_bound(
                        p, resolver.children, resolver.counts, resolver.term, kept, codes,
                        hero, boundary.reach, coefficients)
                    truth = resolver.trace(p, root, hero, boundary.reach)[1][root]
                    np.testing.assert_array_less(truth - float(TOLERANCE), upper)
                    exact_safe = bool(np.max(truth - boundary.cap) <= TOLERANCE)
                    prefix_safe = bool(np.max(upper - boundary.cap) <= TOLERANCE)
                    assert not prefix_safe or exact_safe
                    cases.append(dict(checkpoint=name, hero=hero, root=int(root), depth=depth,
                                      candidate=label, bounds=upper.tolist(), cbv=truth.tolist(),
                                      exact_safe=exact_safe, prefix_safe=prefix_safe,
                                      max_slack_chips=float(np.max(upper - truth)),
                                      prefix_nodes=len(kept), expanded_nodes=len(resolver.subtrees[root])))
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    chart = GameChart('leduc', include_face=False)
    nash = behavior(chart.game, solve(chart.game), chart.neutral_tree)
    resolver = Resolver(chart)
    average, _, _ = evaluate_policy(read_checkpoint(args.inputs / 'seed-42.pt.gz'), 'average',
                                    Features(chart))
    rows = audit_bounds(resolver, nash, 'nash') + audit_bounds(resolver, average, 'seed-42-average')
    args.output.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n')
