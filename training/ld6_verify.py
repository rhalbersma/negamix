"""Cross-check the LD6 adapters against the independent reference. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from four_quadrant_cfr import exploit, procedural
from generic_neural_tree import best_responses, evaluate, forward, policy
from ld6 import ACCEPT, OBSERVATION, actions, channel, ld6, seat
import ld6_reference as ref


def public_of(phase, claims):
    public = sum(((claim, ACCEPT) for claim in claims), ())
    return public if phase == 'claim' else public[:-1]


def reference_rows(tree, game):
    """Generic row of every reference information set, asserting slot labels agree."""
    index = {tuple(map(int, g)): i for i, g in enumerate(tree.groups)}
    rows = []
    for s, table in enumerate(game.seats):
        mapped = []
        for key, i in table.keys.items():
            actor, phase, claims, rolls = key
            public = public_of(phase, claims)
            if not actor == s == seat(public) or actions(public) != table.labels[i]:
                raise AssertionError(f'reference key {key} disagrees with the adapter')
            mapped.append(index[(OBSERVATION[public], channel(rolls))])
        rows.append(np.asarray(mapped))
    if sorted(np.concatenate(rows).tolist()) != list(range(len(tree.counts))):
        raise AssertionError('information sets are not in bijection')
    return rows


def to_generic(tree, rows, behaviour):
    p = np.zeros((len(tree.counts), tree.data[-1]))
    for s in (0, 1):
        for i, row in zip(rows[s], behaviour[s]):
            p[i, :len(row)] = row
    return p


def from_generic(game, rows, p):
    return [ref.realization(game.seats[s], [p[i, :len(game.seats[s].labels[k])]
                                            for k, i in enumerate(rows[s])]) for s in (0, 1)]


def profiles(tree, game, x, y, rows, seed=20261201):
    """LP equilibrium (uniform zero-parent rows), uniform, and seeded random profiles."""
    lp = to_generic(tree, rows, [ref.behavioural(game.seats[0], x), ref.behavioural(game.seats[1], y)])
    rng = np.random.default_rng(seed)
    named = [('lp', lp), ('uniform', policy(np.zeros_like(lp), tree.counts))]
    named += [(f'random-{k}', policy(rng.random(lp.shape), tree.counts)) for k in range(3)]
    named.append(('random-peaked', policy(rng.random(lp.shape) ** 8, tree.counts)))
    return named


def agreement(tree, game, A, p, rows):
    xs, ys = from_generic(game, rows, p)
    br0, br1, half = ref.security(game, A, xs, ys)
    generic = best_responses(p, tree.data)
    _, root = evaluate(p, forward(p, tree.data), tree.data, 0)
    return dict(independent_best_responses=[br0, br1], repository_best_responses=generic.tolist(),
                independent_half_nashconv=half, repository_exploit=exploit(p, tree.data),
                max_best_response_difference=float(np.max(np.abs(generic - [br0, br1]))),
                exploit_difference=abs(exploit(p, tree.data) - max(0., half)),
                value_difference=abs(root - float(xs @ (A @ ys))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    tree = ld6()
    build = perf_counter() - start
    game, A, x, y, summary = ref.reference()
    rows = reference_rows(tree, game)
    checks = {name: agreement(tree, game, A, p, rows) for name, p in profiles(tree, game, x, y, rows)}
    start = perf_counter()
    implicit = procedural('ld6')
    discovery = perf_counter() - start
    mapping = np.array([implicit.indices[tuple(map(int, g))] for g in tree.groups])
    parents = np.array([(mapping[j] if j >= 0 else -1, a) for j, a in tree.data[7]])
    owners, info = tree.data[1], tree.data[2]
    procedural_match = dict(
        keys=bool(np.array_equal(implicit.groups[mapping], tree.groups)),
        counts=bool(np.array_equal(implicit.counts[mapping], tree.counts)),
        seats=bool(np.array_equal(implicit.seats[mapping], tree.seats)),
        parents=bool(np.array_equal(implicit.parent_seq[mapping], parents)),
        occurrences=bool(np.array_equal(implicit.occurrences[mapping],
                                        np.bincount(info[owners >= 0], minlength=len(tree.counts)))),
        identity_order=bool(np.array_equal(mapping, np.arange(len(mapping)))),
        discovery_seconds=discovery)
    phase = tree.observations[tree.groups[np.maximum(info, 0), 0], 0]
    materialized = dict(histories=len(owners), roll=int(np.sum(owners == -2)),
                        claim=int(np.sum((owners >= 0) & (phase == 0))),
                        response=int(np.sum((owners >= 0) & (phase == 1))),
                        terminal=int(np.sum(owners == -1)),
                        infosets=np.bincount(tree.seats).tolist(),
                        sequences=[int(tree.counts[tree.seats == s].sum()) + 1 for s in (0, 1)],
                        build_seconds=build)
    result = dict(reference=summary, materialized=materialized, procedural=procedural_match,
                  best_response_agreement=checks)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
