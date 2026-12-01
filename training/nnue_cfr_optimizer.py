"""Analytic FP64 NNUE transfer of the discounted CFR ladder. SPDX-License-Identifier: BSL-1.0."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import forecast, inference_seconds, load, model, parameter_count, save
from cfr_optimizer import SCHEDULES, step
from generic_neural_cfr import canonical
from run_cfr_optimizer import TARGETS


GUARD = 2e-13


@torch.no_grad()
def decode(game, net, r_scale, a_mass):
    out = forecast(game, net, np.zeros((len(game.seat), 2*game.channels)), None)
    indices = game.row_obs, game.row_rank
    counts = game.game.counts
    r = canonical(out.regret.numpy()[indices].copy(), counts, GUARD) * r_scale
    a = canonical(out.average.numpy()[indices].copy(), counts, GUARD) * a_mass
    p = game.rows(net.probabilities(out.policy, game.features.legal).numpy())
    return p, r, a


@torch.no_grad()
def train(game, cfg, horizon, path, emit, resume=False):
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    schedule = SCHEDULES[cfg['method']]
    net = model(game, cfg, True)
    meta = dict(iteration=0, elapsed=0., regret_scale=1., average_mass=0., crossed=[])
    if resume:
        old = load(path)
        if cfg != old['cfg']:
            raise ValueError('resume configuration differs')
        meta = old['stats']
        net.load_state_dict(old['net'])
        torch.set_rng_state(old['torch_rng'])
        np.random.set_state(old['numpy_rng'])
    for t in range(meta['iteration'] + 1, horizon + 1):
        tick = perf_counter()
        if t == 1:
            p = rollout(game, net)[0]
            r, average = .1 * p, np.zeros_like(p)
        else:
            p, r, average = decode(game, net, meta['regret_scale'], meta['average_mass'])
        innovation = np.zeros_like(r)
        step(p, r, average, innovation, game.tree, schedule.kind, schedule.alpha,
             schedule.beta, schedule.gamma, schedule.damping, t, t)
        scale = max(1., float(np.max(np.abs(r))))
        a_mass = ((t - 1.) / t) ** schedule.gamma * meta['average_mass'] + 1.
        # PDCFR+ eagerly evaluates the prediction in step. The policy head
        # stores that predicted behavior for the next trajectory. The regret
        # head separately stores the corrected cumulative state.
        if not net.factor_supervised(game, p, game.targets(p), (r / scale, average / a_mass)):
            raise ValueError('width-64 joint chart cannot represent this optimizer state')
        meta.update(iteration=t, regret_scale=scale, average_mass=a_mass,
                    elapsed=meta['elapsed'] + perf_counter() - tick)
        if t <= 32 or t & (t - 1) == 0 or t == horizon or t % 64 == 0:
            current, reach, _, belief = rollout(game, net)
            avg = rollout(game, net, True)[0]
            ea = game.exploit(avg)
            p_fit, r_fit, a_fit = decode(game, net, scale, a_mass)
            truth, mass = game.posterior(reach)
            emit(dict(**cfg, game=game.name, unit='BB/hand', iteration=t,
                      seconds=meta['elapsed'], tree_passes=7*t, critic_calls=2*t,
                      prediction_passes=0, analytic_solves=t, current=game.exploit(current),
                      average=ea, regret_fit_max=float(np.max(np.abs(r_fit-r))),
                      average_mass_fit_max=float(np.max(np.abs(a_fit-average)) / a_mass),
                      current_policy_fit_tv=float(.5*np.abs(p_fit-p).sum(1).max()),
                      belief_tv=float(.5*np.abs(truth-belief)[mass>0.].sum(1).mean()),
                      parameters=parameter_count(net), parameter_bytes=8*parameter_count(net),
                      inference_seconds=inference_seconds(game, net) if t == horizon else None))
            for threshold in TARGETS:
                if ea <= threshold and threshold not in meta['crossed']:
                    meta['crossed'].append(threshold)
                    save(path.with_name(path.name.replace('.pt.gz', f'-gate-{threshold:g}.pt.gz')),
                         net, None, cfg, meta)
        if t == horizon or t % 1024 == 0:
            save(path, net, None, cfg, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=SCHEDULES, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    parser.add_argument('--horizon', type=int, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    game = Benchmark('leduc')
    for method in args.methods:
        for seed in args.seeds:
            cfg = dict(variant='D', width=64, init_bias=.08, seed=seed, method=method,
                       schedule=asdict(SCHEDULES[method]))
            tag = f'nnue-leduc-{seed}-{method}'
            with gzip.open(args.output / f'{tag}.jsonl.gz', 'at' if args.resume else 'wt') as stream:
                def emit(row):
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                train(game, cfg, args.horizon, args.output/f'{tag}.pt.gz', emit, args.resume)
            print(tag, flush=True)


if __name__ == '__main__':
    main()
