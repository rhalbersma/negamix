"""Run and resume the recursive self-play ladder. SPDX-License-Identifier: BSL-1.0."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from recursive_cfr import advance, compile_tree, exploitability, feature_projection, policy_readout, recover
from regression_games import fixture


GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')
SEEDS = (0, 42, 43)
CADENCE = 100
BUDGET = {game: (120_000 if game == 'leduc' else 2_500_000) for game in GAMES}


def run(game, optimizer, neural, seed, output, budget, cadence=CADENCE):
    clock = perf_counter()
    root, unit = fixture(game)
    tree = compile_tree(root)
    rows = tree[-1]
    shape = len(rows), int(max(rows[:, 3]))
    regret = np.zeros(shape)
    if game in GAMES[:3]:
        random = np.random.default_rng(seed)
        regret = random.dirichlet(np.ones(shape[1]), size=shape[0])
    average = np.zeros_like(regret)
    features, inverse, details = (feature_projection(len(rows), seed) if neural else
                                  (np.empty((1, 1)), np.empty((1, 1)), {}))
    if neural:
        regret, average = inverse @ regret, inverse @ average
    config = dict(game=game, unit=unit, optimizer=optimizer, neural=neural, seed=seed, cadence=cadence,
                  alpha=1.5 if optimizer == 'dcfr' else None, beta=.5 if optimizer == 'dcfr' else None,
                  averaging_power=2 if optimizer == 'dcfr' else 1, **details)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'checkpoint.npz'
    step, training, evaluation = 0, 0., 0.
    setup = perf_counter() - clock
    residual = np.zeros(5)
    trace = []
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            if json.loads(str(saved['config'])) != config:
                raise ValueError(f'Checkpoint configuration does not match {output}')
            regret, average, residual = saved['regret'], saved['average'], saved['residual']
            trace = json.loads(str(saved['trace']))
            step = trace[-1]['step']
            training, evaluation = trace[-1]['training_seconds'], trace[-1]['evaluation_seconds']
            setup += float(saved['setup'])
    while not trace or (step < budget and trace[-1]['average_streak'] < 100):
        if trace:
            end = min(step + cadence, budget)
            t = perf_counter()
            regret, average = advance(regret, average, tree, features, inverse, neural,
                                      optimizer == 'dcfr', config['averaging_power'], step, end, residual)
            training += perf_counter() - t
            step = end
        t = perf_counter()
        values = []
        for state in (regret, average):
            target = recover(state, features, rows) if neural else state
            values.append(1e6 * exploitability(policy_readout(target, rows), tree))
        evaluation += perf_counter() - t
        row = dict(step=step, current=values[0], average=values[1], training_seconds=training,
                   evaluation_seconds=evaluation, counterfactual_traversals=2*step,
                   br_traversals=4*(len(trace)+1), projections=3*step+2 if neural else 0,
                   max_residual=float(residual[0]),
                   rms_residual=float(np.sqrt(residual[1] / max(1., residual[2]))),
                   raw_positive_at_zero=int(residual[3]), raw_negative_sign_losses=int(residual[4]))
        for metric in ('current', 'average'):
            previous = trace[-1][f'{metric}_streak'] if trace else 0
            row[f'{metric}_streak'] = previous + 1 if row[metric] < 1. else 0
        trace.append(row)
        if len(trace) % 1000 == 1 or step == budget or row['average_streak'] == 100:
            temporary = output / 'pending.npz'
            np.savez_compressed(temporary, regret=regret, average=average, residual=residual,
                                config=json.dumps(config), trace=json.dumps(trace), setup=setup)
            temporary.replace(checkpoint)
    summary = dict(**config, budget=budget, setup_seconds=setup, histories=len(tree[0]),
                   infosets=len(rows), persistent_parameters=regret.size + average.size +
                   (len(rows)*details['width'] if neural else 0),
                   strategic_parameters=regret.size + average.size,
                   peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   **trace[-1])
    for metric in ('current', 'average'):
        summary[f'{metric}_first'] = next((r['step'] for r in trace if r[metric] < 1.), None)
        summary[f'{metric}_confirmation'] = next((r['step'] for r in trace
                                                  if r[f'{metric}_streak'] >= 100), None)
    (output / 'result.json').write_text(json.dumps(dict(summary=summary, checkpoints=trace), indent=2)+'\n')
    print(game, optimizer, 'neural' if neural else 'tabular', seed, step,
          f"{summary['average']:.6g}", summary['average_confirmation'], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--games', nargs='+', choices=GAMES, default=GAMES)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--require-gate', action='store_true',
                        help='Exit unsuccessfully if any requested average run is censored')
    args = parser.parse_args()
    if args.budget is not None and (args.budget < 0 or args.budget % CADENCE):
        parser.error(f'budget must be a nonnegative multiple of {CADENCE}')
    passed = True
    for game in args.games:
        for optimizer in ('cfr+', 'dcfr'):
            for seed in args.seeds:
                for neural in (False, True):
                    label = f"{game}-{optimizer}-{'neural' if neural else 'tabular'}-{seed}"
                    summary = run(game, optimizer, neural, seed, args.output / label,
                                  BUDGET[game] if args.budget is None else args.budget)
                    passed &= summary['average_confirmation'] is not None
    if args.require_gate and not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
