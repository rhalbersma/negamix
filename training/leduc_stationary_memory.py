"""Fit frozen Leduc self-play targets with Adam. BSL-1.0."""

from argparse import ArgumentParser
import copy
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_net import rollout
from generic_neural_tree import policy
from gradient_selfplay import CODEC, WEIGHTS, Config, Run, Target, encode, relative_error


@torch.no_grad()
def probe(game, net, state, target, regret_scale):
    true_average = policy(state.average, game.game.counts)
    deployed = rollout(game, net, average=True, root_average=True)[0]
    recurrent_current = rollout(game, net)[0]
    rows = game.row_obs, game.row_rank
    legal = game.legal[game.row_obs]
    result = dict(current=game.exploit(recurrent_current), average=game.exploit(deployed))
    fixed_contexts = dict(training=target.ranges,
                          target_average=torch.from_numpy(game.feature_ranges(game.inputs(true_average))))
    for label, inputs in fixed_contexts.items():
        out = net(game.features, inputs)
        estimated_avg = np.maximum(0., out.average.numpy()[rows])**2 * legal * state.mass
        estimated_regret = np.maximum(0., out.regret.numpy()[rows])**2 * legal * regret_scale
        avg = policy(estimated_avg, game.game.counts)
        result[label + '_average'] = game.exploit(avg)
        result[label + '_average_error'] = relative_error(estimated_avg, state.average)
        result[label + '_regret_error'] = relative_error(estimated_regret, state.regret)
        result[label + '_policy_tv_to_deployed'] = float(.5 * np.abs(avg - deployed).sum(1).mean())
    result.update({k + '_loss': float(v) for k, v in target.losses(net).items()})
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fixed-strategy-ranges', action='store_true')
    parser.add_argument('--steps', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--both-contexts', action='store_true',
                        help='add the target average-policy ranges to the trainable average-only fit')
    parser.add_argument('--head', choices=('average', 'regret', 'joint'), action='append',
                        help='select fitting objectives; defaults to all three')
    args = parser.parse_args()
    if args.both_contexts and args.head and args.head != ['average']:
        parser.error('both-context fitting uses only the average-head objective')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with gzip.open(args.checkpoint, 'rb') as stream:
        cfg = Config(**torch.load(stream, weights_only=False)['config'])
    if args.fixed_strategy_ranges and cfg.variant != 'independent':
        parser.error('fixed strategic ranges require the parallel-head checkpoint')
    run = Run(cfg)
    run.restore(args.checkpoint)
    game = run.game
    state = run.read()
    state.average = run.observer.copy()
    if args.fixed_strategy_ranges:
        run.net.fixed_strategy_ranges = True
    memory = encode(game, state, CODEC)
    target = Target(game, state, memory, True, args.both_contexts)
    exact_average = policy(state.average, game.game.counts)
    np.savez_compressed(args.output / 'frozen-targets.npz', regret=state.regret, average=state.average,
                        policy=state.p, clock=state.clock, mass=state.mass)
    expected = dict(target_average=game.exploit(exact_average), target_current=game.exploit(state.p),
                    lr=args.lr, steps=args.steps, both_contexts=args.both_contexts,
                    fixed_strategy_ranges=args.fixed_strategy_ranges or cfg.fixed_strategy_ranges)
    (args.output / 'targets.json').write_text(json.dumps(expected, indent=2) + '\n')
    report_at = {0, 16, 64, 256, 512, 1024, args.steps}
    objectives = ('average',) if args.both_contexts else args.head or ('average', 'regret', 'joint')
    trunk_options = (True,) if args.both_contexts else (False, True)
    for trainable_trunk in trunk_options:
        for objective in objectives:
            net = copy.deepcopy(run.net)
            if not trainable_trunk:
                for name, parameter in net.named_parameters():
                    if name.split('.')[0] not in WEIGHTS:
                        parameter.requires_grad_(False)
            optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=args.lr)
            label = ('trainable-' if trainable_trunk else 'frozen-') + objective
            with (args.output / (label + '.jsonl')).open('w', buffering=1) as stream:
                start = perf_counter()
                for step in range(args.steps + 1):
                    if step in report_at:
                        row = probe(game, net, state, target, memory.global_regret)
                        print(json.dumps(dict(step=step, seconds=perf_counter() - start, **row)), file=stream)
                    if step == args.steps:
                        break
                    optimizer.zero_grad(set_to_none=True)
                    heads = WEIGHTS if objective == 'joint' else (objective,)
                    losses = target.losses(net, heads)
                    total = sum(WEIGHTS[k] * v for k, v in losses.items()) if objective == 'joint' else losses[objective]
                    total.backward()
                    optimizer.step()


if __name__ == '__main__':
    main()
