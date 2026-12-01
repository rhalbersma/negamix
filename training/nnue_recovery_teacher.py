"""Frozen-trajectory fitting controls for the width-64 NNUE. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import policy_targets, rollout
from belief_bootstrap_train import forecast, model, parameter_count
from generic_neural_tree import policy
from nnue_recovery_hybrids import array, belief_loss, errors, positive, row_data


ROLES = ('regret', 'policy', 'average', 'value', 'cfv', 'log_belief')
MODES = (*ROLES, 'joint', 'alternating', 'frozen-belief', 'frozen-trunk', 'factor')


def fit(game, data, seed, t, mode, budget, auxiliary_weight, width, emit):
    torch.manual_seed(seed)
    net = model(game, dict(variant='D', width=width, init_bias=.08), True)
    p = data[f'{t}_current']
    a = data[f'{t}_average_realization']
    r = data[f'{t}_regret']
    scale = max(1., float(np.max(np.abs(r))))
    context = game.feature_ranges(game.inputs(p))
    target = game.targets(p)
    mask = torch.as_tensor(game.legal[game.row_obs])
    desired = dict(regret=torch.as_tensor(r / scale),
                   policy=row_data(game, torch.as_tensor(policy_targets(game, p))),
                   average=torch.as_tensor(a), value=torch.as_tensor(target.value),
                   cfv=torch.as_tensor(target.cfv))
    cf_mask = torch.as_tensor(target.cfv_mask)

    def components():
        out = forecast(game, net, context, target.joint)
        return dict(regret=(row_data(game, out.regret) - desired['regret'])[mask].square().mean(),
                    policy=(row_data(game, out.policy) - desired['policy'])[mask].square().mean(),
                    average=(row_data(game, out.average) - desired['average'])[mask].square().mean(),
                    value=(out.value - desired['value']).square().mean(),
                    cfv=(out.cfv - desired['cfv'])[cf_mask].square().mean(),
                    log_belief=belief_loss(out, game, target))

    def observe():
        out = forecast(game, net, context, target.joint)
        deploy, _, _, _ = rollout(game, net)
        avg_deploy = rollout(game, net, True)[0]
        legal = game.legal
        p_fit = game.rows(array(net.probabilities(out.policy, torch.as_tensor(legal))))
        a_fit = policy(positive(array(row_data(game, out.average)), mask.numpy()), game.game.counts)
        prediction = array(out.log_belief.exp())
        reached = target.reachable
        return dict(current_teacher=game.exploit(p), average_teacher=game.exploit(data[f'{t}_average']),
                    current_fixed_context=game.exploit(p_fit), average_fixed_context=game.exploit(a_fit),
                    current_deployed=game.exploit(deploy), average_deployed=game.exploit(avg_deploy),
                    policy_tv=float(.5 * np.abs(p_fit - p).sum(1).mean()),
                    value_mae=float(np.abs(array(out.value) - target.value).mean()) * game.scale,
                    cfv_mae=float(np.abs(array(out.cfv) - target.cfv)[target.cfv_mask].mean()) * game.scale,
                    belief_tv=float(.5 * np.abs(prediction[reached] - target.joint[reached]).sum(1).mean()),
                    regret=errors(game, r, positive(array(row_data(game, out.regret)) * scale, mask.numpy())))

    clock = perf_counter()
    if mode in ('frozen-belief', 'frozen-trunk'):
        warm = torch.optim.AdamW(net.parameters(), lr=.004)
        for _ in range(budget // 3):
            warm.zero_grad()
            components()['log_belief'].backward()
            warm.step()
        for module in ((net.belief,) if mode == 'frozen-belief' else
                       (net.transform, net.dense1, net.belief, net.dense2)):
            module.requires_grad_(False)
        if mode == 'frozen-trunk':
            net.transform_bias.requires_grad_(False)

    # Measure signed gradient alignment on the commonly shared dense trunk.
    terms = components()
    directions = {}
    for key in ROLES:
        grad, = torch.autograd.grad(terms[key], net.dense1.weight, retain_graph=True) if (
            terms[key].requires_grad and net.dense1.weight.requires_grad) else (None,)
        if grad is not None:
            directions[key] = grad.detach().ravel()
    norms = {key: float(item.norm()) for key, item in directions.items()}
    cosines = {key: float(torch.dot(directions['policy'], item)) /
                    max(1e-300, norms['policy'] * norms[key])
               for key, item in directions.items() if 'policy' in directions and key != 'policy'}

    adam_steps = function_evaluations = 0
    feasible = None
    if mode == 'factor':
        feasible = net.factor_supervised(game, p, target, (r / scale, a))
    else:
        selected = (mode,) if mode in ROLES else ROLES
        weights = dict(regret=1., policy=1., average=1., value=.5 * auxiliary_weight,
                       cfv=auxiliary_weight, log_belief=.05 * auxiliary_weight)

        def objective(index=None):
            losses = components()
            keys = (selected[index % len(selected)],) if mode == 'alternating' else selected
            return sum(weights[key] * losses[key] for key in keys)

        trainable = [x for x in net.parameters() if x.requires_grad]
        adam = torch.optim.AdamW(trainable, lr=.004)
        for index in range(budget):
            adam.zero_grad()
            value = objective(index)
            if value.requires_grad:
                value.backward()
                adam.step()
            adam_steps += 1
        if mode != 'alternating' and budget >= 12:
            quasi = torch.optim.LBFGS(trainable, max_iter=budget // 2, history_size=12,
                                      line_search_fn='strong_wolfe', tolerance_grad=1e-12)

            def closure():
                nonlocal function_evaluations
                quasi.zero_grad()
                value = objective()
                value.backward()
                function_evaluations += 1
                return value

            quasi.step(closure)
    elapsed = perf_counter() - clock
    result = observe()
    emit(dict(game=game.name, seed=seed, iteration=t, mode=mode, width=width,
              adam_steps=adam_steps, lbfgs_evaluations=function_evaluations,
              belief_warmup=budget // 3 if mode in ('frozen-belief', 'frozen-trunk') else 0,
              auxiliary_weight=auxiliary_weight, elapsed=elapsed,
              parameter_count=parameter_count(net), feasible=feasible,
              initial_gradient_norm=norms, initial_policy_cosine=cosines, **result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', choices=GAMES_ORDER, default=GAMES_ORDER)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    parser.add_argument('--modes', nargs='+', choices=MODES, default=(*ROLES, 'joint', 'factor'))
    parser.add_argument('--budget', type=int, default=192)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--auxiliary-weight', type=float, default=1.)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    for name in args.games:
        game = Benchmark(name)
        for seed in args.seeds:
            with np.load(args.references / f'reference-{name}-{seed}.npz') as data:
                last = max(int(x.split('_', 1)[0]) for x in data)
                for t in (8, 128, last):
                    for mode in args.modes:
                        tag = f'teacher-{name}-{seed}-{t}-{mode}-{args.budget}-{args.auxiliary_weight}-{args.width}'
                        with (args.output / f'{tag}.json').open('w') as stream:
                            fit(game, data, seed, t, mode, args.budget, args.auxiliary_weight,
                                args.width, lambda row: json.dump(row, stream, allow_nan=False))
                        print(tag, flush=True)


if __name__ == '__main__':
    main()
