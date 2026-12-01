"""Exact Q1/Q2 per-round cost of KP13, Leduc and LD6. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import exploit, initial, materialized, procedural, procedural_round
from generic_neural_tree import policy


def measure(name, q1_rounds, q2_rounds, method='pdcfr+'):
    schedule = SCHEDULES[method]
    start = perf_counter()
    game = materialized(name)
    build = perf_counter() - start
    tree = game.data
    arrays = {id(a): a for a in (*tree, game.groups) if isinstance(a, np.ndarray)}
    state = initial(game.counts, tree[-1])
    advance(state, tree, schedule, 0, 0)        # JIT on a zero-length batch
    exploit(state[0], tree)
    train, evaluate = [], []
    for t in range(1, q1_rounds + 1):
        clock = perf_counter()
        advance(state, tree, schedule, t - 1, t)
        train.append(perf_counter() - clock)
        clock = perf_counter()
        exploit(policy(state[2], game.counts), tree)
        evaluate.append(perf_counter() - clock)
    start = perf_counter()
    implicit = procedural(name)
    discovery = perf_counter() - start
    other = initial(implicit.counts, implicit.width)
    rounds, edges = [], []
    for t in range(1, q2_rounds + 1):
        before = implicit.generated_edges
        clock = perf_counter()
        procedural_round(implicit, other, schedule, t)
        rounds.append(perf_counter() - clock)
        edges.append(implicit.generated_edges - before)
    clock = perf_counter()
    implicit.best_responses(policy(other[2], implicit.counts))
    q2_evaluation = perf_counter() - clock
    owners = tree[1]
    return dict(game=name, method=method, histories=len(owners),
                terminals=int(np.sum(owners == -1)), chance_nodes=int(np.sum(owners == -2)),
                decision_nodes=int(np.sum(owners >= 0)), infosets=len(game.counts),
                infosets_by_seat=np.bincount(game.seats).tolist(),
                sequences_by_seat=[int(game.counts[game.seats == s].sum()) + 1 for s in (0, 1)],
                public_observations=len(game.observations), width=int(tree[-1]),
                topology_bytes=sum(a.nbytes for a in arrays.values()),
                strategic_bytes=sum(a.nbytes for a in state),
                q1_build_seconds=build, q1_rounds=q1_rounds,
                q1_round_seconds_median=median(train), q1_evaluation_seconds_median=median(evaluate),
                q2_discovery_seconds=discovery, q2_rounds=q2_rounds,
                q2_round_seconds_median=median(rounds), q2_round_edges=edges[-1],
                q2_evaluation_seconds=q2_evaluation)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=['kuhn13', 'leduc', 'ld6'])
    parser.add_argument('--q1-rounds', type=int, default=64)
    parser.add_argument('--q2-rounds', type=int, default=4)
    args = parser.parse_args()
    rows = [measure(name, args.q1_rounds, args.q2_rounds) for name in args.games]
    args.output.write_text(json.dumps(rows, indent=2) + '\n')
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
