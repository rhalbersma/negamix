"""Train or deploy the exact-belief SoG NNUE. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from time import perf_counter

import torch

from benchmark_sog_native import deployment
from published_poker_tree import Leduc
from sog_nnue_training import LeducNNUEInputs, SoGNNUE
from sog_native_deploy import NativeSoG


def train(chart, args):
    agent = SoGNNUE(chart, args.seed, lr=.001, batch=64, steps=4, teacher_rounds=128)
    args.output.mkdir(parents=True, exist_ok=True)
    episode, elapsed = 0, 0.
    if args.resume is not None:
        with gzip.open(args.resume, 'rb') as f:
            old = torch.load(f, weights_only=False)
        if old['seed'] != args.seed:
            raise ValueError('resume checkpoint training seed differs')
        episode, elapsed = old['checkpoint'], old['training_seconds']
        agent.net.load_state_dict(old['net'])
        agent.optimizer.load_state_dict(old['adam'])
        agent.rng.bit_generator.state = old['rng']
        agent.values.extend(old['value_replay'])
        agent.policies.extend(old['policy_replay'])
        vars(agent.training).update(old['training'])
        vars(agent.search).update(old['search'])
    start = perf_counter()
    for checkpoint in args.stages:
        if checkpoint < episode:
            raise ValueError('training checkpoints must be ordered')
        for _ in range(episode, checkpoint):
            agent.episode(100)
        episode = checkpoint
        seconds = elapsed+perf_counter()-start
        state = dict(seed=args.seed, checkpoint=episode, training_seconds=seconds,
                     net=agent.net.state_dict(), adam=agent.optimizer.state_dict(),
                     rng=agent.rng.bit_generator.state, training=vars(agent.training), search=vars(agent.search),
                     value_replay=list(agent.values), policy_replay=list(agent.policies))
        path = args.output/f'nnue-{episode}.pt.gz'
        temporary = path.with_suffix('.tmp')
        with gzip.open(temporary, 'wb', compresslevel=3) as f:
            torch.save(state, f)
        temporary.replace(path)
        print(episode, round(seconds, 3), vars(agent.training), flush=True)


def evaluate(chart, args):
    x = LeducNNUEInputs(chart)
    with args.output.open('x') as out:
        for path in args.weights:
            with gzip.open(path, 'rb') as f:
                saved = torch.load(f, weights_only=False)
            net = x.network()
            net.load_state_dict(saved['net'])
            agent = NativeSoG(x.solver(net).predictor)
            for simulations in args.simulations:
                scores = deployment(agent, chart, x.rows, simulations, tuple(args.eval_seeds))
                row = dict(training_seed=saved['seed'], checkpoint=saved['checkpoint'],
                           training_seconds=saved['training_seconds'], training=saved['training'],
                           selfplay_work=saved['search'], **scores)
                print(json.dumps(row), file=out, flush=True)
                print(row['training_seed'], row['checkpoint'], simulations, scores['exact_seed_mixture_mbb'],
                      scores['mean_seed_mbb'], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--stages', type=int, nargs='+', default=(0, 128, 512))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--weights', type=Path, nargs='+')
    parser.add_argument('--simulations', type=int, nargs='+', default=(0, 33, 100, 300, 1000))
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=(0, 42))
    args = parser.parse_args()
    if args.mode == 'evaluate' and not args.weights:
        parser.error('evaluation requires --weights')
    torch.set_num_threads(1)
    chart = Leduc()
    (train if args.mode == 'train' else evaluate)(chart, args)


if __name__ == '__main__':
    main()
