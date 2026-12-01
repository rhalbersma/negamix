"""Continue the four-quadrant matrix without intervening in the training trajectory. BSL-1.0."""

from argparse import ArgumentParser
from collections import deque
import json
from os import sysconf
from pathlib import Path

import numpy as np
import torch

from closed_loop_cfr import ClosedLoop, Experiment
from four_quadrant_cfr import GAMES
from quadrant_matrix import WINDOW, read_trace, summarize


MILESTONES = (10_000, 31_623, 100_000, 316_228, 1_000_000)


def passing_entry(matrix, section, name):
    alternatives = (section, section + '-512') if section in ('q3', 'q4') else (section,)
    for variant in alternatives:
        entry = matrix.get(f'{variant}/{name}', {})
        if entry.get('latest_pass'):
            return variant, entry
    raise ValueError(f'accuracy gate remains open for {section}/{name}')


def assert_matrix_passes(matrix):
    for game in GAMES:
        for section in ('q1', 'q2', 'q3', 'q4'):
            names = (game,) if section in ('q1', 'q2') else (f'{game}-0', f'{game}-42')
            for name in names:
                passing_entry(matrix, section, name)


@torch.no_grad()
def health(run):
    result = {}
    for label, net in (('current', run.current_net), ('deployed', run.average_net)):
        if net is None:
            continue
        bags = net.accumulators(run.game.features)
        first = net.dense1(bags.reshape(-1, 512)).clamp(0, 1)
        second = net.dense2(first).clamp(0, 1)
        run.neural_batches += 1
        result[label] = dict(
            at_zero=[float(x.eq(0.).double().mean()) for x in (bags, first, second)],
            at_one=[float(x.eq(1.).double().mean()) for x in (bags, first, second)],
            non_finite=sum(int((~p.isfinite()).sum()) for p in net.parameters())
            + sum(int((~x.isfinite()).sum()) for x in (bags, first, second, net.policy(second))),
        )
    result['strategic_non_finite'] = sum(int((~np.isfinite(x)).sum()) for x in run.state)
    statm = Path('/proc/self/statm')
    if statm.exists():
        result['rss_bytes'] = int(statm.read_text().split()[1]) * sysconf('SC_PAGE_SIZE')
    return result


def endurance(root, section, name, output, cap):
    matrix = summarize(root)
    assert_matrix_passes(matrix)
    section, gate = passing_entry(matrix, section, name)
    game = name.split('-')[0]
    exact = section in ('q1', 'q2')
    seed = 0 if exact else int(name.split('-')[1])
    topology = 'procedural' if section.startswith(('q2', 'q4')) else 'materialized'
    mode = 'teacher' if exact else 'joint' if section.endswith('-joint') else 'sparse'
    steps = 512 if section.endswith('-512') else 128
    cfg = Experiment(game, seed, mode, steps, topology=topology)
    run = ClosedLoop(cfg, root / 'charts' / f'{game}.npz')
    run.restore(root / section / name / 'checkpoint.pt.gz')
    if run.rounds != gate['last']['rounds']:
        raise ValueError(f'checkpoint and gate trace disagree for {section}/{name}')
    milestones = iter(t for t in MILESTONES if run.rounds < t <= cap)
    target = next(milestones, None)
    if target is None:
        raise ValueError('cap must include a new endurance milestone')
    output.mkdir(parents=True, exist_ok=True)
    threshold = gate['threshold']
    directory = root / section / name
    trace = directory / 'trace.jsonl'
    if not trace.exists():
        trace = directory / 'trace.jsonl.gz'
    recent = deque(read_trace(trace)[-WINDOW:], maxlen=WINDOW)
    with (output / 'trace.jsonl').open('x', buffering=1) as stream:
        while target is not None:
            run.update()
            health_data = health(run)
            row = run.metrics()
            failed = any(health_data.get(label, {}).get('non_finite', 0)
                         for label in ('current', 'deployed')) or health_data['strategic_non_finite']
            row.update(health=health_data, neural_fits=0 if exact else run.rounds // cfg.batch,
                       exceeded_accuracy_gate=row['deployed'] >= threshold)
            recent.append(dict(current=row['current'], deployed=row['deployed']))
            row['rolling'] = {field: dict(max=max(x[field] for x in recent),
                                         p95=float(np.percentile([x[field] for x in recent], 95)))
                              for field in ('current', 'deployed')}
            print(json.dumps(row), file=stream)
            if failed or run.rounds >= target:
                run.save(output / f'round-{run.rounds}.pt.gz', row)
                if failed:
                    raise FloatingPointError(f'non-finite state at {run.rounds}, trajectory preserved')
                target = next(milestones, None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('section', choices=('q1', 'q2', 'q3', 'q4', 'q3-joint', 'q4-joint'))
    parser.add_argument('name')
    parser.add_argument('output', type=Path)
    parser.add_argument('--cap', type=int, choices=MILESTONES, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    endurance(args.matrix, args.section, args.name, args.output, args.cap)


if __name__ == '__main__':
    main()
