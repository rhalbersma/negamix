"""Measure exact CFR controls and summarize four-quadrant gate evidence. BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from cfr_optimizer import SCHEDULES
from closed_loop_cfr import ClosedLoop, Experiment
from closed_loop_graph import write_public_chart
from four_quadrant_cfr import GAMES, initial
from generic_neural_tree import policy


WINDOW = 32
MICRO = 1e-6
MILLI = 1e-3


def exact_run(game, topology, chart, output, cap):
    started = perf_counter()
    torch.set_num_threads(1)
    cfg = Experiment(game, 0, 'teacher', 128, topology=topology)
    run = ClosedLoop(cfg, chart)
    run.state = initial(run.backend.counts, run.state[0].shape[1])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'trace.jsonl').open('x', buffering=1) as stream:
        first = None
        for t in range(cap + 1):
            if t:
                begin = perf_counter()
                run.backend.advance(run.state, t - 1, t)
                run.training_seconds += perf_counter() - begin
                run.training_passes += run.backend.passes_per_round
            run.rounds = t
            score = run.backend.exploit(policy(run.state[2], run.backend.counts))
            run.evaluation_passes += run.backend.passes_per_exploit
            crossing = first is None and score < MICRO
            if crossing or t % 17 == 0 or t == cap:
                row = dict(rounds=t, deployed=score, current=run.backend.exploit(run.state[0]),
                           adam_steps=0, training_history_passes=run.training_passes,
                           evaluation_history_passes=run.evaluation_passes + run.backend.passes_per_exploit,
                           generated_edges=run.backend.generated_edges,
                           discovery_edges=run.backend.discovery_edges,
                           topology_array_bytes=run.backend.topology_array_bytes,
                           strategic_bytes=sum(x.nbytes for x in run.state),
                           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                           training_seconds=run.training_seconds, seconds=perf_counter() - started)
                run.evaluation_passes += run.backend.passes_per_exploit
                print(json.dumps(row), file=stream)
                if crossing:
                    first = t
                    run.save(output / 'first-micro.pt.gz', row)
            if first is not None and t >= 2176:
                break
    run.save(output / 'checkpoint.pt.gz', row)


def read_trace(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return [json.loads(line) for line in stream]
    return [json.loads(line) for line in path.read_text().splitlines()]


def gate(rows, threshold, window):
    scores = [row['deployed'] for row in rows]
    if len(scores) < window:
        return None, None
    peak = np.lib.stride_tricks.sliding_window_view(scores, window).max(axis=-1)
    indices = np.flatnonzero(peak < threshold)
    crossing = int(indices[0]) + window - 1 if len(indices) else None
    return (None if crossing is None else rows[crossing]), float(peak[-1])


def summarize(root):
    data = {}
    for path in sorted(root.glob('*/*/trace.jsonl*')):
        section, name = path.parent.parent.name, path.parent.name
        game = name.split('-')[0]
        rows = read_trace(path)
        exact = section in ('q1', 'q2')
        level = MILLI if game == 'leduc' and not exact else MICRO
        gate_rows = rows if exact else rows[1:]
        if section.endswith('-512'):
            gate_rows = [row for row in gate_rows if row['rounds'] > 2176]
        first, worst = gate(gate_rows, level, 1 if exact else WINDOW)
        recent = rows[-WINDOW:]
        data[f'{section}/{name}'] = dict(
            threshold=level, first_gate=first, last=rows[-1], worst_last_window=worst,
            latest_pass=first is not None if exact else worst is not None and worst < level,
            deployed_percentile95=float(np.percentile([r['deployed'] for r in recent], 95)),
            current_percentile95=float(np.percentile([r['current'] for r in recent], 95)),
            max_current=max(r['current'] for r in recent),
            projection_current_max=max(r.get('current_max_tv', 0.) for r in recent),
            projection_average_max=max(r.get('average_max_tv', 0.) for r in recent),
            average_target_worst=max(r.get('exact_average', r['deployed']) for r in recent),
            stretch={str(x): gate(rows[1:], x, WINDOW)[0] for x in (1e-4, 1e-5)}
            if game == 'leduc' and not exact else {},
        )
    return data


def main():
    parser = ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    exact = tasks.add_parser('exact')
    exact.add_argument('--game', choices=GAMES, required=True)
    exact.add_argument('--topology', choices=('materialized', 'procedural'), required=True)
    exact.add_argument('--chart', type=Path)
    exact.add_argument('--output', type=Path, required=True)
    exact.add_argument('--cap', type=int, default=40000)
    summary = tasks.add_parser('summary')
    summary.add_argument('root', type=Path)
    charts = tasks.add_parser('charts')
    charts.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.task == 'exact':
        exact_run(args.game, args.topology, args.chart, args.output, args.cap)
    elif args.task == 'summary':
        print(json.dumps(summarize(args.root), indent=2))
    else:
        from belief_bootstrap_game import Benchmark
        args.directory.mkdir(exist_ok=True, parents=True)
        for game in GAMES:
            write_public_chart(Benchmark(game), args.directory / f'{game}.npz')


if __name__ == '__main__':
    main()
