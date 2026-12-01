"""Neural training checkpoints at 0, 1, 2, 4, ..., 1024 strategic iterations.

SPDX-License-Identifier: BSL-1.0.

Uses Codex's width-64 analytic NNUE learner unchanged
(`nnue_cfr_optimizer.train`, PR #50; architecture and analytic projection
from PR #49). His trainer saves at its horizon and supports exact resume, so
running it to horizons 1, 2, 4, ... with resume and copying each saved file
yields checkpoints identical to an uninterrupted run. Iteration 0 is the
seed's freshly initialised network, built by the same calls as `train`.

Each strategic iteration is one complete CFR-family update (exact
deterministic traversal of the network's own play) followed by one analytic
projection, i.e. one neural training iteration.
"""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import model, save
from cfr_optimizer import SCHEDULES
from nnue_cfr_optimizer import train

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')
BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def config(method, seed):
    return dict(variant='D', width=64, init_bias=.08, seed=seed, method=method,
                schedule=asdict(SCHEDULES[method]))


def make(game, method, seed, output):
    cfg = config(method, seed)
    tag = f'nnue-{game.name}-{method}-s{seed}'
    path = output/f'{tag}.pt.gz'
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = model(game, cfg, True)
    save(output/f'{tag}-it0.pt.gz', net, None, cfg,
         dict(iteration=0, elapsed=0., regret_scale=1., average_mass=0., crossed=[]))
    with gzip.open(output/f'{tag}.jsonl.gz', 'wt') as stream:
        def emit(row):
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        for h in BUDGETS[1:]:
            train(game, cfg, h, path, emit, resume=h > 1)
            shutil.copy(path, output/f'{tag}-it{h}.pt.gz')
    path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', default=list(GAMES))
    parser.add_argument('--methods', nargs='+', default=['pdcfr+', 'cfr+'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for name in args.games:
        game = Benchmark(name)
        for method in args.methods:
            for seed in args.seeds:
                make(game, method, seed, args.output)
                print(name, method, seed, flush=True)


if __name__ == '__main__':
    main()
