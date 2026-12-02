# SPDX-License-Identifier: BSL-1.0
"""Native local kernels using the same reduced keys and checkpoints as Mia G2."""

import json
from pathlib import Path

import numpy as np
from negamix_cpp import mia as native

from mia import PROBABILITIES, START, Turn, states
from mia_autonomous import Learner
from mia_cfr import MODES


def advance(state, contest, continuation, q, begin, end, mode, account, accepted, precision):
    account, choices, clamps, deficit = native.advance(
        state, contest, np.ascontiguousarray(continuation, dtype=np.float64), q, begin, end, mode, account,
        accepted.tolist(), int(precision[0]), float(precision[1]))
    accepted[:] = choices
    precision[:] = [clamps, deficit]
    return account


def native_interval(profile):
    """Assemble native local BRs over the shared DAG. Acceptance swaps seats."""
    lower, upper = {}, {}
    for key in states():
        turn = Turn(*key)
        sender, receiver = profile[key]
        contest = turn.challenge()
        upper[key] = native.best_sender(np.ascontiguousarray(receiver), contest,
                                        turn.continuation(lower).astype(np.float64, copy=False), PROBABILITIES)
        lower[key] = native.best_receiver(sender, contest, turn.continuation(upper).astype(np.float64, copy=False), PROBABILITIES)
    return lower[START], upper[START]


def save(learner, path):
    """Atomic replacement of a full numeric checkpoint at a completed block."""
    path = Path(path)
    metadata = dict(version=1, mode=MODES[learner.mode], method=learner.method,
                    calls=learner.calls, cache_hits=learner.cache_hits, backups=learner.backups)
    arrays = {}
    for i, key in enumerate(states()):
        for slot, x in enumerate(learner.tables[key]):
            arrays[f'table_{i}_{slot}'] = x
        arrays[f'used_{i}'] = learner.used[key]
    keys = states()
    arrays.update(values=[learner.values[k] for k in keys], clocks=[learner.clocks[k] for k in keys],
                  accounts=[learner.account[k] for k in keys], accepted=[learner.accepted[k] for k in keys],
                  precision=[learner.precision[k] for k in keys])
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as file:
        np.savez_compressed(file, metadata=json.dumps(metadata), **arrays)
    temp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].item())
        if meta['version'] != 1:
            raise ValueError('unsupported Mia checkpoint version')
        keys = states()
        values = data['values']
        pinned = dict(zip(keys, values, strict=True)) if meta['method'] == 'pinned' else None
        learner = Learner(meta['mode'], meta['method'], pinned, kernel=advance)
        learner.calls, learner.cache_hits, learner.backups = (meta[k] for k in ('calls', 'cache_hits', 'backups'))
        for i, key in enumerate(keys):
            for slot, x in enumerate(learner.tables[key]):
                x[:] = data[f'table_{i}_{slot}']
            learner.used[key][:] = data[f'used_{i}']
            learner.values[key] = float(values[i])
        for attribute, array in (('clocks', 'clocks'), ('account', 'accounts'),
                                 ('accepted', 'accepted'), ('precision', 'precision')):
            setattr(learner, attribute, dict(zip(keys, data[array], strict=True)))
    return learner


def main():
    import argparse
    from time import perf_counter

    from mia import best_response_interval
    from mia_autonomous import METHODS
    from mia_units import MBB_PER_CASH_UNIT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS[1:], default='depth-first')
    parser.add_argument('--mode', choices=MODES, default='bh')
    parser.add_argument('--rounds', type=int, default=8192)
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--backend', choices=('python', 'cpp'), required=True)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.block < 1:
        parser.error('rounds and block must be positive')
    if args.resume and (args.backend != 'cpp' or args.method == 'bottom-up'):
        parser.error('resume requires a continuously updated native schedule')
    kernel = {'python': None, 'cpp': advance}[args.backend]
    parameters = {} if kernel is None else dict(kernel=kernel)
    warmup = Learner(args.mode, args.method, **parameters)
    start = perf_counter()
    warmup.step(1)
    warm_seconds = perf_counter()-start
    learner = load(args.resume) if args.resume else Learner(args.mode, args.method, **parameters)
    previous = learner.clocks[START]
    if learner.method != args.method or MODES[learner.mode] != args.mode or args.rounds <= previous:
        parser.error('method, mode and rounds must be compatible with the checkpoint')
    start = perf_counter()
    if args.method == 'bottom-up':
        learner.step(args.rounds)
    else:
        for end in range(previous + args.block, args.rounds, args.block):
            learner.step(end)
        learner.step(args.rounds)
    elapsed = perf_counter()-start
    score = native_interval if args.backend == 'cpp' else best_response_interval
    metrics = {}
    start = perf_counter()
    for label, avg in (('current', False), ('average', True)):
        lo, hi = score(learner.profiles(avg))
        metrics[label+'_mbb_per_hand'] = MBB_PER_CASH_UNIT*float((hi-lo)/2.)
    evaluation = perf_counter()-start
    print(json.dumps(dict(method=args.method, mode=args.mode, backend=args.backend, rounds=args.rounds,
                          warmup_seconds=warm_seconds, update_seconds=elapsed, evaluation_seconds=evaluation,
                          terminal_guard_choices=np.sum(list(learner.accepted.values()), axis=0).tolist(),
                          **learner.memory(), **metrics), allow_nan=False))
    if args.save:
        save(learner, args.save)


if __name__ == '__main__':
    main()
