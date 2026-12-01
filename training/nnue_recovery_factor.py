"""Constructive FP64 projection control for recurrent NNUE CFR+. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import rollout
from belief_bootstrap_train import forecast, inference_seconds, load, model, parameter_count, save
from generic_neural_cfr import canonical
from generic_neural_tree import evaluate, forward, policy, realization, strategic_step
from nnue_recovery_hybrids import array, averaging_rate, row_data
from nnue_recovery_reference import GUARD


@torch.no_grad()
def train(game, cfg, horizon, path, emit, resume=False):
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    net = model(game, cfg, True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)  # No gradient or optimizer steps in this control.
    state = dict(iteration=0, elapsed=0., traversals=0, scale=1., best=None, crossed=[])
    if resume:
        old = load(path)
        if old['cfg'] != cfg:
            raise ValueError('resume configuration differs')
        net.load_state_dict(old['net'])
        optimizer.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['torch_rng'])
        np.random.set_state(old['numpy_rng'])
        state = old['stats']
    counts = game.game.counts
    seats = game.game.seats
    discounted = cfg['method'] == 'dcfr'
    cutoff = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    for t in range(state['iteration'] + 1, horizon + 1):
        clock = perf_counter()
        if t == 1:
            raw = rollout(game, net)[0]
            r = .1 * raw
            a = np.zeros_like(r)
        else:
            # The constructive chart's first layer reads public sparse
            # features only and ignores the likelihood inputs. Infer all
            # strategic rows in one call; roundoff is relative to each head.
            out = forecast(game, net, np.zeros((len(game.seat), 6)), None)
            r = canonical(array(row_data(game, out.regret)).copy(), counts, GUARD) * state['scale']
            a = canonical(array(row_data(game, out.average)).copy(), counts, GUARD)
            raw = policy(r, counts)
        reach = forward(raw, game.tree)
        rate = averaging_rate(t, 2 if discounted else 1)
        a = (1. - rate) * a + rate * realization(raw, reach, game.tree)
        canonical(a, counts, GUARD)
        weights = (t**1.5 / (1. + t**1.5), t**.5 / (1. + t**.5))
        for seat in (0, 1):
            q, _ = evaluate(raw, reach, game.tree, seat)
            strategic_step(r, raw, q, counts, seats, seat, discounted, *weights)
            canonical(r, counts, GUARD)
            if seat == 0:
                raw = policy(r, counts)
                reach = forward(raw, game.tree)
        p = policy(r, counts)
        targets = game.targets(p)
        scale = max(1., float(np.max(np.abs(r))))
        if not net.factor_supervised(game, p, targets, (r / scale, a)):
            raise ValueError('width insufficient for the joint constructive target chart')
        state.update(iteration=t, scale=scale,
                     elapsed=state['elapsed'] + perf_counter() - clock,
                     traversals=state['traversals'] + 7)
        if (t & (t - 1)) == 0 or t == horizon or t % 256 == 0:
            current, reach, _, belief = rollout(game, net)
            average = rollout(game, net, True)[0]
            ec, ea = game.exploit(current), game.exploit(average)
            # Audit the chart using the newly fitted arrays before discarding them.
            p_error = float(.5 * np.abs(p - current).sum(1).max())
            a_error = float(.5 * np.abs(policy(a, counts) - average).sum(1).max())
            truth, mass = game.posterior(reach)
            belief_tv = float(.5 * np.abs(truth - belief)[mass > 0.].sum(1).mean())
            state['best'] = ea if state['best'] is None else min(state['best'], ea)
            emit(dict(**cfg, game=game.name, iteration=t, current=ec, average=ea,
                      elapsed=state['elapsed'], traversals=state['traversals'], optimizer_steps=0,
                      analytic_solves=t, policy_tv=p_error, average_tv=a_error, belief_tv=belief_tv,
                      inference_seconds=inference_seconds(game, net) if t == horizon else None,
                      parameter_count=parameter_count(net)))
            for threshold in cutoff:
                if ea <= threshold and threshold not in state['crossed']:
                    state['crossed'].append(threshold)
                    save(path.with_name(path.name.replace('.pt.gz', f'-gate-{threshold:g}.pt.gz')),
                         net, optimizer, cfg, state)
            if t % 2048 == 0 or t == horizon:
                save(path, net, optimizer, cfg, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', choices=GAMES_ORDER, default=GAMES_ORDER)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    parser.add_argument('--horizon', type=int, default=65536)
    parser.add_argument('--method', choices=['cfr+', 'dcfr'], default='cfr+')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    for name in args.games:
        game = Benchmark(name)
        for seed in args.seeds:
            cfg = dict(variant='D', width=64, init_bias=.08, seed=seed, method=args.method)
            tag = f'factor-{name}-{args.method}-{seed}'
            path = args.output / f'{tag}.pt.gz'
            with (args.output / f'{tag}.jsonl').open('a' if args.resume else 'w') as stream:
                def emit(row):
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                train(game, cfg, args.horizon, path, emit, args.resume)
            print(tag, flush=True)


if __name__ == '__main__':
    main()
