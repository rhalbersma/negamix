"""Staged search-distillation experiments in a process pool.

SPDX-License-Identifier: BSL-1.0.

usage: python run_distill.py --stage <name> --output <dir> [--workers 4] [--skip-existing] [--only ...]

Stages
  tabular   exact-storage control: the algorithm without approximation (ladder x K x warm start)
  neural    W64 NNUE student, cumulative ReBeL warm start, teacher effort K (ladder x K x 2 seeds)
  schedule  Leduc learning-rate schedule and Adam steps per round at the working K
  window    Leduc replay window (rounds kept) at the working K
  liftoff   Leduc buffer averaging with the best Adam schedule, K 16/64, 512/1024 rounds, two seeds
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from distill import Config, run

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc')
SEEDS = (0, 42)


def stage(name):
    runs = []
    if name == 'tabular':
        for g in GAMES:
            for k in (1, 4, 16, 64):
                runs.append((f'{g}-tab-none-K{k}', dict(game=g, mode='tabular', warm='none', iterations=k, rounds=512)))
                runs.append((f'{g}-tab-fixed-K{k}', dict(game=g, mode='tabular', iterations=k, rounds=512)))
                runs.append((f'{g}-tab-cum-K{k}', dict(game=g, mode='tabular', growth='cumulative', iterations=k,
                                                        rounds=512)))
    elif name == 'neural':
        for g in GAMES:
            for k in (4, 16, 64):
                for s in SEEDS:
                    runs.append((f'{g}-nn-K{k}-s{s}', dict(game=g, growth='cumulative', iterations=k, rounds=512, seed=s,
                                                           steps=64, lr=3e-4, halve_every=128, time_limit=1800)))
    elif name == 'schedule':
        for lr, halve in ((3e-4, 0), (3e-4, 128), (1e-3, 64), (1e-4, 0)):
            for steps in (64, 256):
                runs.append((f'leduc-nn-K64-lr{lr:g}-h{halve}-G{steps}',
                             dict(game='leduc', growth='cumulative', iterations=64, rounds=512, steps=steps, lr=lr,
                                  halve_every=halve, time_limit=2400)))
    elif name == 'window':
        for window in (1, 4, 16, 64):
            runs.append((f'leduc-nn-K64-win{window}', dict(game='leduc', growth='cumulative', iterations=64, rounds=512,
                                                            window=window, steps=64, lr=3e-4, halve_every=128,
                                                            time_limit=2400)))
    elif name == 'liftoff':
        # Buffer averaging (teacher averages its new iterates; replay buffer combines rounds by realisation
        # mass, uniform round weights) with the best Adam schedule found in the 'schedule' stage.
        for k in (16, 64):
            for rounds, halve in ((512, 64), (1024, 128)):
                for s in SEEDS:
                    runs.append((f'leduc-nn-buf-K{k}-R{rounds}-s{s}',
                                 dict(game='leduc', growth='cumulative', average='buffer', window=100000, round_weight=0.,
                                      iterations=k, rounds=rounds, steps=256, lr=1e-3, halve_every=halve, seed=s,
                                      time_limit=5400)))
    elif name == 'effort':
        # Larger teacher effort per round (still far from solving Leduc in one call: see the cold controls).
        for k in (128, 256):
            runs.append((f'leduc-tab-none-K{k}', dict(game='leduc', mode='tabular', warm='none', iterations=k, rounds=2)))
            runs.append((f'leduc-tab-buf-K{k}', dict(game='leduc', mode='tabular', growth='cumulative', average='buffer',
                                                     window=100000, round_weight=0., iterations=k, rounds=512)))
            for s in SEEDS:
                runs.append((f'leduc-nn-buf-K{k}-R512-s{s}',
                             dict(game='leduc', growth='cumulative', average='buffer', window=100000, round_weight=0.,
                                  iterations=k, rounds=512, steps=256, lr=1e-3, halve_every=64, seed=s,
                                  time_limit=5400)))
    elif name == 'width':
        # Track 1 of the local-search milestone: one matched W128 run of the strongest W64 configuration
        # (buffer averaging, K=64, 512 rounds, 256 Adam steps, lr 1e-3 halved every 64 rounds).
        for s in SEEDS:
            runs.append((f'leduc-nn-buf-K64-R512-W128-s{s}',
                         dict(game='leduc', width=128, growth='cumulative', average='buffer', window=100000,
                              round_weight=0., iterations=64, rounds=512, steps=256, lr=1e-3, halve_every=64, seed=s,
                              time_limit=7200)))
    elif name == 'weighting':
        for w in ('sqrt', 'uniform'):
            runs.append((f'leduc-nn-buf-K64-R512-{w}-s0',
                         dict(game='leduc', growth='cumulative', average='buffer', window=100000, round_weight=0.,
                              iterations=64, rounds=512, steps=256, lr=1e-3, halve_every=64, weighting=w,
                              time_limit=5400)))
    else:
        raise ValueError(name)
    return runs


def job(args):
    tag, overrides, output = args
    return tag, run(Config(**overrides), output, tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    out = args.output/args.stage
    out.mkdir(parents=True, exist_ok=True)
    todo = [(t, o, out) for t, o in stage(args.stage)
            if (not args.skip_existing or not (out/f'{t}.json').exists())
            and (not args.only or any(x in t for x in args.only))]
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, a) for a in todo]):
            tag, res = f.result()
            print(tag, json.dumps({k: res[k] for k in ('rounds', 'exploit', 'best', 'updates', 'adam')}), flush=True)


if __name__ == '__main__':
    main()
