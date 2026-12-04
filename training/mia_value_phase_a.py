# SPDX-License-Identifier: BSL-1.0
"""Frozen Mia Phase A value ablations and independent deployment measurements."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mia import PROBABILITIES, best_response_interval, equilibrium, profile_values, states
from mia_nnue import ACTIONS, TYPES, Encoder, deployment_outputs, loss_for, read_profile
from mia_units import BB_PER_CASH_UNIT, MBB_PER_CASH_UNIT
from negamix_nnue import NegamixNNUE, distribution_kl


def network(encoder, width, seed, objective='joint'):
    model = NegamixNNUE(encoder.num_features, TYPES, ACTIONS, width=width, joint_input=False,
                       independent_chance=True).double().initialize(30000+seed)
    if objective in ('scalar', 'consistent'):
        model.entry = torch.nn.Linear(width, 1).double()
        rng = torch.Generator().manual_seed(40000+seed)
        with torch.no_grad():
            model.entry.weight.normal_(0., .025, generator=rng)
            model.entry.bias.zero_()
    return model


def entry_indices(encoder):
    return torch.tensor([encoder.roller[key, 0] for key in states()])


def scalar_boundaries(encoder, model, ranges):
    ids = entry_indices(encoder)
    with torch.no_grad():
        out = encoder.forward(model, ids, None if ranges is None else ranges[ids])
        return {key: float(v) for key, v in zip(states(), model.entry(out['strategic_latent']).flatten(), strict=True)}


def entry_values(encoder, values):
    return {key: float(PROBABILITIES @ values[encoder.roller[key, 0], 0].numpy())
            for key in states()}


def entry_error(values, reference):
    error = [abs(values[key]-reference[key]) for key in reference]
    return dict(mean_entry_error_mbb=MBB_PER_CASH_UNIT*float(np.mean(error)),
                max_entry_error_mbb=MBB_PER_CASH_UNIT*max(error))


@torch.no_grad()
def metrics(encoder, model, target, reference, explicit=False):
    result = {}
    start = perf_counter()
    deployments = deployment_outputs(encoder, model, target, include_learned=not explicit)
    inference_seconds = perf_counter()-start
    own = encoder.beliefs(encoder.decode(deployments['teacher']['policy'])) if hasattr(model, 'entry') else None
    for context, out in deployments.items():
        policy = out['policy']
        lo, hi = best_response_interval(encoder.decode(policy))
        typed = (out['values']-target.value).abs()[target.vw > 0]
        value_mse = typed.square().mean()
        tv = 0.5*(policy-target.policy).abs().sum(-1)
        kl = distribution_kl(target.policy, policy)
        belief_tv = 0.5*(out['learned_ranges'][:, 0]-target.belief[:, 0]).abs().sum(-1)
        result[context] = dict(exploitability_mbb_per_hand=MBB_PER_CASH_UNIT*float((hi-lo)/2),
                               typed_value_rmse_mbb=MBB_PER_CASH_UNIT*float(value_mse.sqrt()),
                               typed_value_mae_mbb=MBB_PER_CASH_UNIT*float(typed.mean()),
                               typed_value_max_mbb=MBB_PER_CASH_UNIT*float(typed.max()),
                               full_deployment_inference_seconds=inference_seconds,
                               policy_tv=float((tv*target.pw).sum()/target.pw.sum()),
                               policy_kl=float((kl*target.pw).sum()/target.pw.sum()),
                               belief_tv=float((belief_tv*target.bw).sum()/target.bw.sum()),
                               **entry_error(entry_values(encoder, out['values']), reference))
        if explicit and getattr(model, '_pv_only', False):
            result[context].pop('belief_tv')
        if hasattr(model, 'entry'):
            ranges = {'teacher': target.belief, 'own': own, 'learned': None}[context]
            result[context]['scalar'] = entry_error(scalar_boundaries(encoder, model, ranges), reference)
    return result


def gradient_diagnostics(encoder, model, target, seed, reduction, weights):
    from mia_value_gradients import measure
    entries = list(measure(encoder, model, target, seed, batches=2, policy_reduction=reduction))
    for entry in entries:
        entry['weighted_norms'] = {name: n*weights[name] for name, n in entry['norms'].items()}
    return entries


@torch.no_grad()
def feature_diagnostics(encoder, model, target):
    from nnue_objective_study import feature_rank
    parts = [encoder.forward(model, ids, target.belief[ids])
             for ids in torch.arange(len(encoder.rows)).split(256)]
    result = {}
    for name in ('latent', 'strategic_latent'):
        z = torch.cat([part[name] for part in parts])
        result[name] = dict(**feature_rank(z), zero_fraction=(z == 0).double().mean().item(),
                            one_fraction=(z == 1).double().mean().item())
    return result


def train(encoder, target, reference, seed, args):
    model = network(encoder, args.width, seed, args.objective)
    model._pv_only = args.objective == 'pv'
    chance = torch.from_numpy(PROBABILITIES)
    first = torch.zeros(len(encoder.rows), dtype=torch.bool)
    first[entry_indices(encoder)] = True
    scalar_target = target.value[:, 0] @ chance
    rng = torch.Generator().manual_seed(seed)
    adam = torch.optim.Adam(model.parameters(), lr=.002)
    recipe = dict(seed=seed, teacher=args.teacher, objective=args.objective, width=args.width,
                  value_weight=args.value_weight, policy_coefficient=args.policy_coefficient,
                  policy_reduction=args.policy_reduction)
    start_step, schedule_steps = 0, args.steps
    if args.resume_checkpoints:
        saved = args.resume_checkpoints[seed]
        if any(saved.get(key) != value for key, value in recipe.items()):
            raise ValueError(f'incompatible Phase A checkpoint for seed {seed}')
        if saved.get('teacher_sha256', args.teacher_sha256) != args.teacher_sha256:
            raise ValueError('frozen teacher bytes differ from checkpoint')
        start_step = saved['step']
        schedule_steps = saved.get('schedule_steps', start_step)
        if not 0 < schedule_steps <= start_step < args.steps:
            raise ValueError('resume endpoint must exceed the checkpoint step')
        model.load_state_dict(saved['model'])
        adam.load_state_dict(saved['adam'])
        rng.set_state(saved['rng'])
    checkpoints = {start_step, 128, 512, 1024, 2048, 8192, args.steps}
    if start_step:
        checkpoints.add((start_step + args.steps) // 2)
    if args.evaluate_every:
        checkpoints.update(range(start_step, args.steps + 1, args.evaluate_every))
    elapsed = 0.
    started = perf_counter()
    for step in range(start_step, args.steps+1):
        if step in checkpoints:
            elapsed += perf_counter()-started
            row = dict(seed=seed, adam_steps=step, objective=args.objective, width=args.width,
                       parameter_count=sum(p.numel() for p in model.parameters()), training_seconds=elapsed,
                       value_weight=args.value_weight, policy_coefficient=args.policy_coefficient,
                       policy_reduction=args.policy_reduction,
                       contexts=metrics(encoder, model, target, reference, explicit=args.explicit or args.objective == 'pv'))
            if args.explicit or args.objective == 'pv':
                weights = dict(policy=args.policy_coefficient, value=args.value_weight,
                               belief=float(args.objective == 'joint'))
                row['gradients'] = gradient_diagnostics(encoder, model, target, seed,
                                                        args.policy_reduction, weights)
                row['feature_rank'] = feature_diagnostics(encoder, model, target)
            print(json.dumps(row, allow_nan=False), flush=True)
            started = perf_counter()
        if step == args.steps:
            break

        def sample(rows):
            return rows[torch.randint(len(rows), (96,), generator=rng)]

        ids = torch.cat((sample(encoder.roller_indices), sample(encoder.receiver_indices)))
        out = encoder.forward(model, ids, target.belief[ids])
        loss, terms = loss_for(encoder, model, ids, target, out=out)
        adam.param_groups[0]['lr'] = .002/(1+3*step/schedule_steps)
        adam.zero_grad()
        if args.policy_reduction == 'public_sum':
            terms['policy'] = terms['policy']*target.pw[ids].sum()/len(ids)
        if args.objective == 'value':
            loss = terms['value']
        elif args.objective == 'pv':
            loss = args.policy_coefficient*terms['policy'] + args.value_weight*terms['value']
        elif args.objective == 'joint':
            loss = terms['belief'] + args.value_weight*terms['value'] + args.policy_coefficient*terms['policy']
        if args.objective in ('scalar', 'consistent'):
            selected = first[ids].to(torch.float64)
            scalar = model.entry(out['strategic_latent']).flatten()
            scalar_loss = (torch.nn.functional.huber_loss(scalar, scalar_target[ids], reduction='none')
                           * selected).sum()/selected.sum().clamp_min(1.)
            if args.objective == 'scalar':
                loss = scalar_loss
            else:
                typed = out['values'][:, 0] @ chance
                consistency = (.5*(typed-scalar).square()*selected).sum()/selected.sum().clamp_min(1.)
                loss = loss + scalar_loss + consistency
        loss.backward()
        adam.step()
    if args.save:
        suffix = args.objective
        if args.explicit or args.objective == 'pv':
            suffix += f'-p{args.policy_coefficient:g}-{args.policy_reduction}'
        torch.save(dict(model=model.state_dict(), adam=adam.state_dict(), seed=seed, step=args.steps,
                        rng=rng.get_state(), schedule_steps=schedule_steps,
                        teacher_sha256=args.teacher_sha256, **{k: v for k, v in recipe.items() if k != 'seed'}),
                   args.save/f'{args.teacher}-{suffix}-{args.width}-{seed}-{args.steps}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--objective', choices=('value', 'joint', 'scalar', 'consistent', 'pv'), default='value')
    parser.add_argument('--value-weight', type=float, default=1.)
    parser.add_argument('--policy-coefficient', type=float, default=1.)
    parser.add_argument('--policy-reduction', choices=('mean', 'public_sum'), default='mean')
    parser.add_argument('--explicit', action='store_true')
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--steps', type=int, default=2048)
    parser.add_argument('--evaluate-every', type=int, default=0,
                        help='additional independently evaluated Adam-step interval')
    parser.add_argument('--save', type=Path)
    parser.add_argument('--checkpoints', nargs='+', type=Path)
    parser.add_argument('--resume-checkpoints', nargs=2, type=Path,
                        help='paired Adam/RNG checkpoints; --steps sets the absolute endpoint')
    args = parser.parse_args()
    args.teacher_sha256 = None
    if args.profile:
        with args.profile.open('rb') as stream:
            args.teacher_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    if args.resume_checkpoints:
        if args.checkpoints or not args.save or not args.profile:
            parser.error('resume requires --profile and --save and excludes --checkpoints')
        saved = [torch.load(path, weights_only=True) for path in args.resume_checkpoints]
        args.resume_checkpoints = {state['seed']: state for state in saved}
        if set(args.resume_checkpoints) != {0, 42}:
            parser.error('resume requires one checkpoint per seed (0, 42)')
    if args.evaluate_every < 0:
        parser.error('evaluation interval must be nonnegative')
    if args.steps < 1 or args.width < 1:
        parser.error('steps and width must be positive')
    if not np.isfinite(args.policy_coefficient) or args.policy_coefficient <= 0.:
        parser.error('policy coefficient must be finite and positive')
    if not np.isfinite(args.value_weight) or args.value_weight <= 0:
        parser.error('value weight must be finite and positive')
    if args.objective not in ('joint', 'pv') and args.value_weight != 1.:
        parser.error('value weight applies to joint and PV training')
    torch.set_num_threads(1)
    encoder = Encoder()
    if args.profile is None:
        reference, teacher, _ = equilibrium()
        args.teacher = 'lp'
    else:
        teacher = read_profile(args.profile)
        reference = profile_values(teacher)
        args.teacher = 'autonomous'
    target = encoder.targets(teacher, reference)
    if args.checkpoints:
        for path in args.checkpoints:
            saved = torch.load(path, weights_only=True)
            if saved.get('teacher', 'lp') != args.teacher:
                raise ValueError(f'checkpoint uses a different teacher: {path}')
            width = saved.get('width', 64)
            model = network(encoder, width, saved['seed'], saved.get('objective', 'joint'))
            model.load_state_dict(saved['model'])
            model._pv_only = saved.get('objective')=='pv'
            row = dict(seed=saved['seed'], objective=saved.get('objective', 'joint'),
                       width=width, parameter_count=sum(p.numel() for p in model.parameters()),
                       adam_steps=saved['step'], policy_coefficient=saved.get('policy_coefficient', 1.),
                       policy_reduction=saved.get('policy_reduction', 'mean'),
                       contexts=metrics(encoder, model, target, reference,
                                        explicit=args.explicit or saved.get('objective')=='pv'))
            if args.explicit:
                row['feature_rank'] = feature_diagnostics(encoder, model, target)
                weights = dict(policy=saved.get('policy_coefficient', 1.), value=saved.get('value_weight', 1.),
                               belief=float(saved.get('objective', 'joint') == 'joint'))
                row['gradients'] = gradient_diagnostics(encoder, model, target, saved['seed'],
                                                        saved.get('policy_reduction', 'mean'), weights)
            print(json.dumps(row, allow_nan=False), flush=True)
        return
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    for seed in (0, 42):
        train(encoder, target, reference, seed, args)


if __name__ == '__main__':
    main()
