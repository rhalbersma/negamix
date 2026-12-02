# SPDX-License-Identifier: BSL-1.0
"""Single-threaded native B/BH optimizer benchmark and exact best-response evaluation."""
import argparse
import hashlib
import json
from time import perf_counter

import negamix_cpp
import numpy as np


GAMES = ('pennies', 'pennies-biased', 'rps', 'rps-biased', 'perturbed',
         'kuhn', 'kuhn13', 'leduc', 'ld6', 'mia')
SCHEDULES = ('cfr+', 'dcfr+', 'pdcfr+', 'h-pdcfr+', 'b-pdcfr+', 'bh-pdcfr+')


def initial(game, meta):
    shape = (len(meta['counts']), meta['width'])
    return (game.policy(np.zeros(shape)), *(np.zeros(shape) for _ in range(3)))


def points(maximum):
    return [0, *sorted({t for t in (1, 10, 30, 100, 300, 1000, 1500, 2000, 3000,
                                   5000, 10000, 15000, 20000, maximum) if t <= maximum})]


def benchmark(name, schedule, topology, maximum):
    tick = perf_counter()
    game = negamix_cpp.Game(name, topology)
    meta = game.info()
    state = initial(game, meta)
    budget = negamix_cpp.PredictionBudget()
    guarded = schedule in SCHEDULES[-2:]
    setup = perf_counter() - tick
    elapsed = scored = scratch = previous = 0
    history_passes = 2 if topology == 'procedural' else (3 if guarded else 4)
    for t in points(maximum):
        tick = perf_counter()
        if guarded:
            scratch = max(scratch, game.advance_guarded(*state, t-previous, budget, schedule))
        else:
            game.advance(*state, previous, t, schedule)
        elapsed += perf_counter() - tick
        tick = perf_counter()
        average_br = game.best_responses(game.policy(state[2])).tolist()
        current_br = game.best_responses(state[0]).tolist()
        scored += perf_counter() - tick
        snapshot = budget.snapshot() if guarded else None
        candidate_passes = 0
        if guarded:
            _, _, _, accepted, _ = snapshot
            alternate = 0 if schedule == 'bh-pdcfr+' else 1
            candidate_passes = t + accepted[alternate] + 2*accepted[2]
        yield dict(game=name, schedule=schedule, topology=topology, rounds=t, optimize_seconds=elapsed,
                   setup_seconds=setup, history_visits=int(t*meta['histories']*history_passes),
                   average_exploit=max(0., sum(average_br)/2), current_exploit=max(0., sum(current_br)/2),
                   average_br=average_br, current_br=current_br, scoring_seconds=scored,
                   base_strategic_bytes=sum(x.nbytes for x in state),
                   representation_bytes=meta['representation_bytes'], topology_bytes=meta['topology_bytes'],
                   base_scratch_bytes=meta['scratch_bytes'], extra_persistent_bytes=budget.memory_bytes if guarded else 0,
                   extra_scratch_bytes=scratch, budget=snapshot,
                   candidate_realization_row_visits=candidate_passes*len(meta['counts']),
                   state_sha256=[hashlib.sha256(array).hexdigest() for array in state])
        previous = t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', nargs='+', choices=GAMES, default=GAMES)
    parser.add_argument('--schedules', nargs='+', choices=SCHEDULES, default=SCHEDULES)
    parser.add_argument('--topology', choices=('materialized', 'procedural'), default='materialized')
    parser.add_argument('--small', type=int, default=4000)
    parser.add_argument('--leduc', type=int, default=30000)
    parser.add_argument('--ld6', type=int, default=3000)
    parser.add_argument('--mia', type=int, default=8192)
    args = parser.parse_args()
    for name in args.games:
        horizon = dict(leduc=args.leduc, ld6=args.ld6, mia=args.mia).get(name, args.small)
        for schedule in args.schedules:
            if name == 'mia':
                from mia_benchmark import benchmark as local_benchmark
                trace = local_benchmark(schedule, points(horizon))
            else:
                trace = benchmark(name, schedule, args.topology, horizon)
            for row in trace:
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
