# SPDX-License-Identifier: BSL-1.0
"""Learn cash-game continuations on the fixed 61-key Mia DAG."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from mia import (PROBABILITIES, START, TOP, Turn, best_receiver, best_response_interval,
                 best_sender, equilibrium, profile_value, states)
from mia_cfr import MODES, advance, initial, readout, sender_flow


METHODS = ('pinned', 'bottom-up', 'simultaneous', 'depth-first')


def dependencies(key):
    claim, throws = key
    return tuple((m, j) for m in range(claim+1, TOP) for j in range(1, throws+1))


class Learner:
    def __init__(self, mode, method, pinned=None, *, kernel=advance):
        if method not in METHODS:
            raise ValueError(f'unknown continuation method {method}')
        if (pinned is not None) != (method == 'pinned'):
            raise ValueError('only the pinned control may receive LP values')
        self.kernel = kernel
        self.method, self.mode = method, MODES.index(mode)
        self.turns = {key: Turn(*key) for key in states()}
        self.contests = {key: turn.challenge() for key, turn in self.turns.items()}
        self.children = {key: dependencies(key) for key in self.turns}
        self.tables = {key: initial(turn.throws, turn.claims) for key, turn in self.turns.items()}
        self.values = pinned.copy() if pinned is not None else dict.fromkeys(self.turns, 0.)
        self.used = {key: turn.continuation(self.values) for key, turn in self.turns.items()}
        self.clocks = dict.fromkeys(self.turns, 0)
        self.account = dict.fromkeys(self.turns, 0.)
        self.accepted = {key: np.zeros(3, dtype=np.int64) for key in self.turns}
        self.precision = {key: np.zeros(2) for key in self.turns}
        self.calls = self.cache_hits = self.backups = 0

    def local(self, key, end, source):
        turn = self.turns[key]
        continuation = self.used[key] = turn.continuation(source)
        self.account[key] = self.kernel(self.tables[key], self.contests[key], continuation, PROBABILITIES,
                                    self.clocks[key], end, self.mode, self.account[key],
                                    self.accepted[key], self.precision[key])
        self.clocks[key] = end
        self.calls += 1
        if self.method == 'pinned':
            return
        sender, defend = readout(self.tables[key], True)
        _, challenged, mass = sender_flow(sender, self.contests[key], PROBABILITIES)
        self.backups += 1
        return float(np.sum(defend*challenged+(1-defend)*mass*continuation))

    def step(self, end):
        if self.method == 'pinned':
            for key in self.turns:
                self.local(key, end, self.values)
        elif self.method == 'bottom-up':
            if any(self.clocks.values()):
                raise ValueError('bottom-up fits each key once at the requested horizon')
            for key in self.turns:
                self.values[key] = self.local(key, end, self.values)
        elif self.method == 'simultaneous':
            self.values = {key: self.local(key, end, self.values) for key in self.turns}
        else:
            visited = set()

            def visit(key):
                if key in visited:
                    self.cache_hits += 1
                    return
                for child in self.children[key]:
                    visit(child)
                self.values[key] = self.local(key, end, self.values)
                visited.add(key)

            visit(START)
            assert len(visited) == len(self.turns)

    def profiles(self, average):
        return {key: readout(x, average) for key, x in self.tables.items()}

    def memory(self):
        # Numeric payload only. The public adjacency is also counted in entries.
        arrays = (sum(x.nbytes for t in self.tables.values() for x in t) +
                  sum(x.nbytes for d in (self.contests, self.used, self.accepted, self.precision)
                      for x in d.values()))
        return dict(numeric_bytes=arrays+3*8*len(self.turns),
                    public_dependency_edges=sum(map(len, self.children.values())))


def evaluate(trial, oracle):
    average = trial.profiles(True)
    work = dict(local_calls=trial.calls, value_backups=trial.backups, depth_first_reuses=trial.cache_hits,
                roller_backups=sum(trial.clocks[key]*t.counting()['sender_rows'] for key, t in trial.turns.items()),
                receiver_backups=sum(trial.clocks[key]*t.counting()['receiver_rows'] for key, t in trial.turns.items()),
                guard_choices=np.sum(list(trial.accepted.values()), axis=0).tolist(),
                roundoff_clamps=int(sum(x[0] for x in trial.precision.values())), **trial.memory())
    current_br = best_response_interval(trial.profiles(False))
    average_br = best_response_interval(average)
    local, continuation, propagated = {}, {}, {}
    for key, turn in trial.turns.items():
        p, d = average[key]
        used = trial.used[key]
        lo = best_receiver(turn, p, used, PROBABILITIES)
        hi = best_sender(turn, d, used, PROBABILITIES)
        local[key] = max(0., hi-lo)
        continuation[key] = float(np.max(np.abs(used-turn.continuation(oracle))))
        # Value of the observed profile in its last actually optimized local game.
        _, challenge, mass = sender_flow(p, trial.contests[key], PROBABILITIES)
        represented = float(np.sum(d*challenge+(1-d)*mass*used))
        residual = max(abs(lo-represented), abs(hi-represented))
        propagated[key] = residual + continuation[key]
    stitched_opening = profile_value(average)
    return dict(current_exploit=max(0., (current_br[1]-current_br[0])/2),
                average_exploit=max(0., (average_br[1]-average_br[0])/2),
                average_security_interval=list(average_br), opening_value=trial.values[START],
                exact_profile_opening_value=stitched_opening,
                exact_profile_opening_value_error=abs(stitched_opening-oracle[START]),
                opening_value_error=abs(trial.values[START]-oracle[START]),
                mean_value_error=float(np.mean([abs(v-oracle[k]) for k, v in trial.values.items()])),
                max_local_gap=max(local.values()), opening_local_gap=local[START],
                opening_continuation_error=continuation[START], max_continuation_error=max(continuation.values()),
                opening_profile_value_bound=propagated[START], **work)


def benchmark(method, mode, checkpoints, block, oracle):
    make = lambda: Learner(mode, method, oracle if method == 'pinned' else None)
    learner, previous, total = make(), 0, 0.
    for end in checkpoints:
        if method == 'bottom-up':
            learner, previous, total = make(), 0, 0.
        begun = perf_counter()
        if end > previous:
            if method in ('simultaneous', 'depth-first'):
                cursor = previous
                while cursor < end:
                    cursor = min(end, cursor+block)
                    learner.step(cursor)
            else:
                learner.step(end)
        total += perf_counter()-begun
        yield dict(rounds=end, schedule=mode, method=method, optimization_seconds=total,
                   **evaluate(learner, oracle))
        previous = end
    return learner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--schedules', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--checkpoints', nargs='+', type=int, default=[0, 128, 512, 2048, 8192])
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--checkpoints-out', type=Path)
    args = parser.parse_args()
    if args.block < 1 or min(args.checkpoints) < 0:
        parser.error('block must be positive and checkpoints nonnegative')
    oracle, _, _ = equilibrium()
    # Warm all shape signatures without using the pinned oracle.
    warmup = Learner('bh', 'bottom-up')
    warmup.step(1)
    if args.checkpoints_out:
        args.checkpoints_out.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        for mode in args.schedules:
            run = benchmark(method, mode, sorted(set(args.checkpoints)), args.block, oracle)
            while True:
                try:
                    row = next(run)
                except StopIteration as end:
                    if args.checkpoints_out:
                        learner = end.value
                        profiles = learner.profiles(True)
                        np.savez_compressed(args.checkpoints_out/f'{method}-{mode}.npz', **{
                            f'{c}_{n}_{key}': p for (c, n), pair in profiles.items()
                            for key, p in zip(('roller', 'receiver'), pair, strict=True)})
                    break
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
