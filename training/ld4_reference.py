# SPDX-License-Identifier: BSL-1.0
"""Independent sequence-form reference for ReBeL's one-die four-face game."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from four_quadrant_cfr import parity, procedural, tabular_run
from ld6 import actions
from ld6_benchmark import LD6Benchmark
from ld6_reference import Game, Seat, behavioural, flows, payoff, solve
from ld6_verify import agreement, profiles, to_generic


def enumerate_reference():
    seats = (Seat(), Seat())
    terminals = []
    nodes = dict(deal=1, decision=0, terminal=0)

    def visit(dice, bids, actor, sequences):
        nodes['decision'] += 1
        last = bids[-1] if bids else -1
        options = tuple(range(last + 1, 8)) + ((8,) if bids else ())
        seat = seats[actor]
        i = seat.register((bids, dice[actor]), sequences[actor], options)
        for offset, action in enumerate(options):
            following = list(sequences)
            following[actor] = seat.first[i] + offset
            if action != 8:
                visit(dice, bids + (action,), 1 - actor, tuple(following))
                continue
            nodes['terminal'] += 1
            quantity, face = 1 + last // 4, last % 4
            valid = sum((die == face or die == 3) for die in dice) >= quantity
            utility = (2 * actor - 1) if valid else (1 - 2 * actor)
            terminals.append((*following, 1. / 16., float(utility)))

    for dice in product(range(4), repeat=2):
        visit(dice, (), 0, (0, 0))
    return Game(seats, terminals, nodes)


def reference(extra_profiles=()):
    started = perf_counter()
    game = enumerate_reference()
    A = payoff(game)
    E, F = map(flows, game.seats)
    v0, x, r0 = solve(A, E, F)
    v1, y, r1 = solve(-A.T.tocsr(), F, E)
    bench = LD6Benchmark('ld4')
    tree = bench.game
    indices = {tuple(group): i for i, group in enumerate(tree.groups)}
    public = bench.rules.observations
    rows = []
    for s, seat in enumerate(game.seats):
        mapped = []
        for (history, die), i in seat.keys.items():
            path = tuple(bid + 1 for bid in history)
            idx = indices[public[path], die]
            assert s == tree.seats[idx]
            assert seat.labels[i] == tuple(a - 1 if a != 'doubt' else 8
                                          for a in actions(path, bench.rules.faces, bench.rules.fixed_deal))
            mapped.append(idx)
        rows.append(mapped)
    assert sorted(rows[0] + rows[1]) == list(range(len(tree.counts)))
    assert len(tree.data[1]) == sum(game.nodes.values())
    tests = profiles(tree, game, x, y, rows)
    procedural_game = procedural('ld4')
    for attr in ('groups', 'counts', 'seats'):
        np.testing.assert_array_equal(getattr(tree, attr), getattr(procedural_game, attr))
    np.testing.assert_array_equal(tree.data[7], procedural_game.parent_seq)
    np.testing.assert_array_equal(procedural_game.occurrences,
                                  np.bincount(tree.data[2][tree.data[2] >= 0]))
    evaluations = {}
    for name, sigma in [*tests, *extra_profiles]:
        result = agreement(tree, game, A, sigma, rows)
        assert max(result[k] for k in ('max_best_response_difference','exploit_difference','value_difference')) < 1.e-12
        reach = bench.inputs(sigma)
        dense, mass = bench.posterior(reach)
        dense = dense.reshape(-1, bench.channels, bench.channels)
        possible = mass > 0.
        left, right, independent = bench.posterior_factors(reach)
        np.testing.assert_array_equal(possible, independent)
        np.testing.assert_allclose(dense[possible], (left[:, :, None]*right[:, None, :])[possible],
                                   atol=1e-14, rtol=0.)
        evaluations[name] = result
    assert max(r0, r1, abs(v0 + v1), evaluations['lp']['repository_exploit']) < 1.e-9
    comparisons = {method:parity('ld4', method, 2) for method in ('cfr+','pdcfr+')}
    for comparison in comparisons.values():
        assert all(all(row['bitwise'].values()) and row['seat_values_bitwise']
                   for row in comparison['checks'])
    summary = dict(nodes=game.nodes, histories=sum(game.nodes.values()), public_states=len(public),
                   terminal_public_states=len(public) - 1, maximum_decision_depth=9,
                   infosets=[len(s.keys) for s in game.seats],
                   sequences=[s.sequences for s in game.seats], payoff_nonzeros=int(A.nnz),
                   flows=[list(E[0].shape), list(F[0].shape)], lp_values=[v0,v1],
                   flow_residuals=[r0,r1], profiles=evaluations,
                   parity=comparisons,
                   elapsed_s=perf_counter() - started)
    sigma = to_generic(tree, rows, [behavioural(game.seats[0],x), behavioural(game.seats[1],y)])
    return summary, sigma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rounds', type=int, default=32768)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary, sigma = reference()
    (args.output/'reference.json').write_text(json.dumps(summary, indent=2)+'\n')
    np.savez_compressed(args.output/'equilibrium.npz', policy=sigma)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('parity','profiles')}), flush=True)
    for method in ('cfr+', 'pdcfr+'):
        dest = args.output/method
        dest.mkdir(exist_ok=True)
        tabular_run('ld4', method, args.rounds, dest)
    result = {}
    strategies = []
    for method in ('cfr+', 'pdcfr+'):
        with np.load(args.output/method/'final.npz') as data:
            strategies.extend((f'{method}/{kind}', data[kind]) for kind in ('current','deployed'))
    independent, _ = reference(strategies)
    for name, _ in strategies:
        result[name] = independent['profiles'][name]
    (args.output/'tabular-independent.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
