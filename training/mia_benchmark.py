# SPDX-License-Identifier: BSL-1.0
"""Mia LP reference, rational certificates and optimizer comparison."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from mia import START, Turn, best_response_interval, equilibrium, profile_value, states
from mia_cfr import MODES, advance, initial, readout
from mia_units import MBB_PER_CASH_UNIT


def enclosure(lower, upper, places=18):
    """Outward enclosure by decimal rationals; never stringify huge numerators."""
    grid = 10**places
    return dict(lower=str((lower*grid).__floor__()), upper=str((upper*grid).__ceil__()),
                denominator=str(grid))


@lru_cache(maxsize=1)
def reference():
    start = perf_counter()
    values, profiles, work = equilibrium()
    wall = perf_counter()-start
    lower, upper = best_response_interval(profiles, exact=True)
    if upper-lower > 1e-12:
        raise AssertionError('global LP policy fails exact certificate')
    rows = list(work.values())
    counts = dict(local_games=len(work), post_throw_public_states=sum(n for _, n in states()),
                  receiver_public_states=sum(row['receiver_rows'] for row in rows),
                  forced_receiver_states=sum(n for _, n in states()))
    for key in ('sender_rows', 'receiver_rows', 'sender_actions', 'receiver_actions', 'variables',
                'equalities', 'inequalities', 'nonzeros', 'highs_iterations', 'solve_seconds'):
        counts[key] = sum(row[key] for row in rows)
    report = dict(value=values[START], exact_interval=enclosure(lower, upper),
                  float_interval=[float(lower), float(upper)], interval_width=float(upper-lower),
                  setup_seconds=wall, counts=counts, local_turns=[
                      dict(previous=c, throws=n, **stats) for (c, n), stats in work.items()])
    return values, profiles, report


def spell(mode):
    return mode.removesuffix('-pdcfr+') if mode in ('h-pdcfr+', 'b-pdcfr+', 'bh-pdcfr+') else mode


def benchmark(schedule, checkpoints):
    values, _, ref = reference()
    mode = MODES.index(spell(schedule))
    games = {key: Turn(*key) for key in states()}
    inputs = {key: (turn.challenge(), turn.continuation(values), turn.chance)
              for key, turn in games.items()}
    policy = {key: initial(turn.throws, turn.claims) for key, turn in games.items()}
    counters = {key: np.zeros(3, dtype=np.int64) for key in games}
    accounts = dict.fromkeys(games, 0.)
    precision = {key: np.zeros(2) for key in games}
    previous, seconds = 0, 0.
    warmup = perf_counter()
    # Exercise each layout dispatched by Numba on disposable rows.
    for key, turn in games.items():
        advance(initial(turn.throws, turn.claims), *inputs[key], 0, 1, mode, 0.,
                np.zeros(3, dtype=np.int64), np.zeros(2))
    warmup = perf_counter()-warmup
    for t in checkpoints:
        begun = perf_counter()
        for key in games:
            accounts[key] = advance(policy[key], *inputs[key], previous, t, mode, accounts[key], counters[key], precision[key])
        seconds += perf_counter()-begun
        current = {key: readout(x, False) for key, x in policy.items()}
        average = {key: readout(x, True) for key, x in policy.items()}
        climbed = dict(game='mia', schedule=schedule, rounds=t, optimize_seconds=seconds,
                       setup_seconds=ref['setup_seconds'], warmup_seconds=warmup)
        for name, profile in [('current', current), ('average', average)]:
            lo, hi = best_response_interval(profile)
            climbed[name+'_br_interval'] = [float(lo), float(hi)]
            climbed[name+'_exploit'] = float(max(0., hi-lo)/2)
        climbed['average_value'] = profile_value(average)
        count = np.sum(list(counters.values()), axis=0)
        climbed['sender_backups'] = t*ref['counts']['sender_rows']
        climbed['receiver_backups'] = t*ref['counts']['receiver_rows']
        alternate = 1 if mode == 4 else 0
        attempts = 0 if mode < 4 else sum(
            (v[alternate]+2*v[2])*games[key].counting()['sender_rows']
            for key, v in counters.items())
        climbed['sender_flow_rows'] = 2*climbed['sender_backups']+int(attempts)
        climbed['guard_acceptance'] = count.tolist() if mode >= 4 else None
        climbed['clamp_count'] = int(sum(v[0] for v in precision.values()))
        climbed['max_roundoff_deficit'] = float(max(v[1] for v in precision.values()))
        climbed['opening_account'] = accounts[START] if mode >= 4 else None
        if t == checkpoints[-1]:
            lo, hi = best_response_interval(average, exact=True)
            climbed['certified_average_interval'] = enclosure(lo, hi)
            climbed['certified_average_exploit'] = float(max(0, hi-lo)/2)
        yield climbed
        previous = t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=int, nargs='+', default=[0, 32, 128, 512, 2048, 8192])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, profiles, ref = reference()
    (args.output/'lp.json').write_text(json.dumps(ref, indent=2)+'\n')
    np.savez_compressed(args.output/'lp-policy.npz', **{
        f'{c}_{n}_{key}': p for (c, n), pair in profiles.items()
        for key, p in zip(('roller', 'receiver'), pair, strict=True)})
    with (args.output/'convergence.jsonl').open('w', buffering=1) as stream:
        for schedule in MODES:
            for row in benchmark(schedule, sorted(set(args.checkpoints))):
                print(json.dumps(row, allow_nan=False), file=stream)
                print(schedule, row['rounds'], MBB_PER_CASH_UNIT*row['average_exploit'], 'mBB/hand', flush=True)


if __name__ == '__main__':
    main()
