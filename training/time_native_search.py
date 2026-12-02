# SPDX-License-Identifier: BSL-1.0
"""Interleaved single-core timing of native search configurations (median of repeats, load recorded).

Each repeat constructs every configuration and times its setup and a fixed number of rounds, cycling through the
configurations so that slow drifts in host load affect all of them alike. Run alone, single-threaded.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import load
from run_native_search import loadavg

CONFIGS = [
    # game, horizon, boundary, nested iterations, rounds per measurement
    ('leduc', 'full', 'profile', 0, 512),
    ('leduc', 'round', 'profile', 0, 512),
    ('leduc', 'd4', 'profile', 0, 512),
    ('leduc', 'd1', 'nested', 256, 16),
    ('leduc', 'd2', 'nested', 256, 16),
    ('leduc', 'd3', 'nested', 256, 16),
    ('leduc', 'd4', 'nested', 256, 16),
    ('leduc', 'd5', 'nested', 256, 16),
    ('leduc', 'd6', 'nested', 256, 16),
    ('leduc', 'round', 'nested', 256, 16),
    ('kuhn13', 'full', 'profile', 0, 512),
    ('kuhn13', 'd2', 'nested', 256, 32),
    ('ld6', 'full', 'profile', 0, 16),
    ('ld6', 'd4', 'profile', 0, 64),
    ('ld6', 'd4', 'nested', 32, 2),
]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    samples = {}
    loads = []
    for _ in range(args.repeats):
        loads.append(loadavg())
        for game, horizon, boundary, nested, rounds in CONFIGS:
            for topology in ('materialized', 'procedural'):
                key = f'{game}/{horizon}/{boundary}{nested or ""}/{topology}'
                t0 = perf_counter()
                s = ns.Search(game, topology, horizon, boundary, nested_iterations=max(nested, 1))
                setup = perf_counter() - t0
                s.advance(1)  # first (cold) round excluded
                t0 = perf_counter()
                s.advance(rounds)
                per = (perf_counter() - t0) / rounds
                w = s.work()
                samples.setdefault(key, []).append(dict(setup=setup, round=per,
                                                        histories_per_round=(w['histories'] + w['nested_histories']) / (rounds + 1),
                                                        memory=s.memory()))
        loads.append(loadavg())
    out = {}
    for key, xs in samples.items():
        out[key] = dict(setup_median=float(np.median([x['setup'] for x in xs])),
                        round_median=float(np.median([x['round'] for x in xs])),
                        round_min=float(min(x['round'] for x in xs)), round_max=float(max(x['round'] for x in xs)),
                        histories_per_round=xs[-1]['histories_per_round'],
                        ns_per_history=float(np.median([x['round'] for x in xs])) * 1e9 / max(1., xs[-1]['histories_per_round']),
                        memory=xs[-1]['memory'])
    Path(args.output).write_text(json.dumps(dict(loadavg=loads, repeats=args.repeats, timings=out), indent=1) + '\n')
    for key, v in out.items():
        print(f"{key:40s} setup {v['setup_median']*1e3:8.2f} ms  round {v['round_median']*1e3:9.3f} ms "
              f"[{v['round_min']*1e3:.3f}, {v['round_max']*1e3:.3f}]  {v['ns_per_history']:.1f} ns/history")


if __name__ == '__main__':
    main()
