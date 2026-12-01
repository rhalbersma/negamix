"""Measure fit error with frozen targets and the established Adam recipe. BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from closed_loop_cfr import ClosedLoop, Experiment
from generic_neural_tree import policy


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--mode', choices=('sparse', 'joint'), required=True)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = ClosedLoop(Experiment(args.game, args.seed, args.mode, args.steps))
    run.restore(args.checkpoint, more_steps=args.steps > 128)
    current = run.state[0].copy()
    deployed = policy(run.state[2], run.backend.counts)
    with args.output.open('x') as stream:
        for index in range(17):
            if index:
                run.fit(run.current_net, current, 'current')
                run.fit(run.average_net, deployed, 'deployed')
            row = run.metrics()
            row['extra_fits'] = index
            print(json.dumps(row), file=stream)


if __name__ == '__main__':
    main()
