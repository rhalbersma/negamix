# SPDX-License-Identifier: BSL-1.0
"""Sequence-form Leduc references and exhaustive, geometric CFR traces."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from cfr_optimizer import SCHEDULES, advance
from four_quadrant_cfr import exploit, initial, materialized, save
from generic_neural_tree import best_responses, policy
from pinned_root_oracle import PinnedOracle

GAMES = ('kuhn', 'kuhn13', 'lp3', 'lp13')


def equilibrium(game, output):
    start = perf_counter()
    oracle = PinnedOracle(game, seat=0)
    solution = oracle.equilibrium
    neutral = initial(game.counts, game.data[-1])[0]
    profile = oracle.behavior(solution.realization, neutral)
    # Decode the opponent's optimal realization plan in the same behavioral coordinates.
    for i in oracle.rows_by_seat[1]:
        weights = np.maximum(0., [solution.reply[oracle.index[1][i, a]] for a in range(game.counts[i])])
        if weights.sum() > 0.:
            profile[i, :len(weights)] = weights/weights.sum()

    plans = []
    for seat in (0, 1):
        plan = np.ones(oracle.flow[seat].shape[1])
        for i in oracle.rows_by_seat[seat]:
            parent = oracle.index[seat][tuple(game.data[7][i])]
            for a in range(game.counts[i]):
                plan[oracle.index[seat][i, a]] = plan[parent]*profile[i, a]
        plans.append(plan)
    lower = oracle.support(oracle.payoff.T@plans[0], 1, minimize=True)
    upper = oracle.support(oracle.payoff@plans[1], 0, minimize=False)
    direct = best_responses(profile, game.data)
    np.testing.assert_allclose(direct, (upper, -lower), atol=2e-9, rtol=0.)
    if upper - lower > 2e-8:
        raise RuntimeError(f'equilibrium bracket too wide: {upper - lower:g}')
    np.savez_compressed(output/'equilibrium.npz', policy=profile, groups=game.groups,
                        seat0=plans[0], seat1=plans[1], lower=lower, upper=upper)
    return dict(value=solution.value, lower=lower, upper=upper, residual=solution.residual,
                game_br=direct.tolist(), payoff_shape=oracle.payoff.shape,
                payoff_nnz=oracle.payoff.nnz, flow_rows=[m.shape[0] for m in oracle.flow],
                seconds=perf_counter()-start)


def trace_cfr(game, method, rounds, output):
    state = initial(game.counts, game.data[-1])
    tree = game.data
    schedule = SCHEDULES[method]
    advance(state, tree, schedule, 0, 0)
    exploit(state[0], tree)
    beg = perf_counter()
    train_seconds = 0.
    previous = 0
    trace = []
    for step in (0, *[2**k for k in range(rounds.bit_length()) if 2**k < rounds], rounds):
        begin = perf_counter()
        advance(state, tree, schedule, previous, step)
        train_seconds += perf_counter()-begin
        deployed = policy(state[2], game.counts)
        entry = dict(rounds=step, current=exploit(state[0], tree), average=exploit(deployed, tree),
                     training_seconds=train_seconds, elapsed_seconds=perf_counter()-beg,
                     history_visits=4*step*len(tree[1]), evaluation_history_visits=6*(len(trace)+1)*len(tree[1]))
        trace.append(entry)
        previous = step
        print(method, entry, flush=True)
    save(output/f'{method}.npz', game, state, rounds, method)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=GAMES, required=True)
    parser.add_argument('--rounds', type=int, default=128)
    parser.add_argument('--method', choices=('cfr+', 'pdcfr+'), nargs='+', default=('cfr+', 'pdcfr+'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    game = materialized(args.game)
    arrays = {id(a): a for a in (*game.data, game.observations, game.groups) if isinstance(a, np.ndarray)}
    result = dict(game=args.game, histories=len(game.data[1]), infosets=len(game.counts),
                  public_states=len(game.observations), topology_bytes=sum(a.nbytes for a in arrays.values()),
                  setup_seconds=perf_counter()-start)
    result['lp'] = equilibrium(game, args.output)
    print(result, flush=True)
    (args.output/'reference.json').write_text(json.dumps(result, indent=2)+'\n')
    result['traces'] = {name: trace_cfr(game, name, args.rounds, args.output) for name in args.method}
    result['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    (args.output/'reference.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
