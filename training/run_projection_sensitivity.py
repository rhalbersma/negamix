"""Compare controlled projection errors from matched exact runs. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from recursive_cfr import advance, compile_tree, direct_policy, exploitability, feature_projection
from regression_games import fixture
from run_recursive_regression import CADENCE, SEEDS
from strategic_perturbations import MODES


# Absolute biases are in cumulative regret units. Other errors are relative.
AMPLITUDES = {
    'exact': (0.,), 'absolute': (1e-6, 1e-4), 'relative': (1e-4, 1e-2),
    'direction': (1e-4, 1e-2), 'magnitude': (1e-6, 1e-4), 'zero-bias': (1e-6, 1e-4),
    'negative-margin': (1e-4, 1e-2), 'average': (1e-5, 1e-3),
}


def run(source, output, game, steps):
    root, unit = fixture(game)
    tree = compile_tree(root)
    rows = tree[-1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, 'wt') as stream:
        for seed in SEEDS:
            features, inverse, _ = feature_projection(len(rows), seed)
            for optimizer in ('cfr+', 'dcfr'):
                initial = source / f'{game}-{optimizer}-neural-{seed}' / 'checkpoint.npz'
                with np.load(initial) as saved:
                    initial_state = saved['regret'], saved['average']
                    start = json.loads(str(saved['trace']))[-1]['step']
                dcfr = optimizer == 'dcfr'
                for mode, name in enumerate(MODES):
                    for amplitude in AMPLITUDES[name]:
                        state = initial_state
                        stats = np.zeros(5)
                        checkpoints = []
                        for step in range(start, start + steps + 1, CADENCE):
                            if step != start:
                                state = advance(*state, tree, features, inverse, True, dcfr,
                                                2 if dcfr else 1, step - CADENCE, step, stats,
                                                mode, amplitude, seed * 1_000_003)
                            current, average = (1e6 * exploitability(direct_policy(head, features, rows), tree)
                                                for head in state)
                            checkpoints.append(dict(step=step, current=current, average=average))
                        stream.write(json.dumps(dict(game=game, unit=unit, optimizer=optimizer, seed=seed,
                                                     mode=name, amplitude=amplitude, start=start,
                                                     checkpoints=checkpoints)) + '\n')
                        stream.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--game', default='kuhn', choices=('kuhn', 'leduc'))
    parser.add_argument('--steps', type=int, default=5_000)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % CADENCE:
        parser.error(f'steps must be a positive multiple of {CADENCE}')
    run(args.source, args.output, args.game, args.steps)
