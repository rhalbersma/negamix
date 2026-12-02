# SPDX-License-Identifier: BSL-1.0
"""Group frozen-teacher errors and measure policy-row substitutions in Mia."""

import argparse
import json
from pathlib import Path

import torch

from mia import RANKS, best_response_interval, equilibrium, profile_values
from mia_nnue import ACTIONS, TYPES, Encoder, deployment_outputs, read_profile
from mia_units import BB_PER_CASH_UNIT, MBB_PER_CASH_UNIT
from negamix_nnue import NegamixNNUE


def groups(encoder):
    previous = torch.tensor([key[0] for key, _, _ in encoder.rows])
    budget = torch.tensor([key[1] for key, _, _ in encoder.rows])
    throw = torch.tensor([j+1 for _, j, _ in encoder.rows])
    actors = torch.tensor([int(claim is not None) for _, _, claim in encoder.rows])
    axes = [('previous_claim', previous, ('opening', *RANKS[:-1])),
            ('throw_budget', budget, (1, 2, 3)),
            ('throw_index', throw, (1, 2, 3)),
            ('acting_role', actors, ('roller', 'receiver'))]
    for axis, field, labels in axes:
        for i, label in enumerate(labels):
            index = i-1 if axis == 'previous_claim' else (i+1 if axis.startswith('throw_') else i)
            rows = field == index
            yield axis, label, rows[:, None, None], rows, None
    all_rows = torch.ones(len(encoder.rows), dtype=torch.bool)
    types = torch.zeros((2, TYPES), dtype=torch.bool)
    for i, rank in enumerate(RANKS):
        types[0, i] = True
        yield 'private_dice', rank, types.clone()[None, :], all_rows, i
        types[0, i] = False
    types[1, 0] = True
    yield 'private_dice', 'receiver_unknown', types[None, :], all_rows, -1


def exploit(encoder, policy):
    lo, hi = best_response_interval(encoder.decode(policy))
    return MBB_PER_CASH_UNIT*float((hi-lo)/2)


@torch.no_grad()
def audit(encoder, model, target):
    for context, out in deployment_outputs(encoder, model, target).items():
        baseline = exploit(encoder, out['policy'])
        tv = 0.5*(out['policy']-target.policy).abs().sum(-1)
        value_error = (out['values']-target.value).square()
        belief_error = 0.5*(out['learned_ranges'][:, 0]-target.belief[:, 0]).abs()
        for axis, group, mask, rows, type_index in groups(encoder):
            policy_mask = mask & (target.pw > 0)
            value_mask = mask & (target.vw > 0)
            belief_mask = rows & (target.bw > 0)
            error = (belief_error.sum(-1) if type_index is None else belief_error[:, type_index])
            graft = torch.where(policy_mask[..., None], target.policy, out['policy'])
            gain = baseline-exploit(encoder, graft) if policy_mask.any() else None
            yield dict(context=context, axis=axis, group=group, policy_rows=int(policy_mask.sum()),
                       value_rows=int(value_mask.sum()), belief_rows=int(belief_mask.sum()),
                       policy_tv=float(tv[policy_mask].mean()) if policy_mask.any() else None,
                       max_policy_tv=float(tv[policy_mask].max()) if policy_mask.any() else None,
                       value_rmse_bb=BB_PER_CASH_UNIT*float(value_error[value_mask].mean().sqrt())
                       if value_mask.any() else None,
                       belief_tv_contribution=float(error[belief_mask].mean())
                       if belief_mask.any() and type_index != -1 else None,
                       deployed_exploitability_mbb_per_hand=baseline,
                       one_group_policy_substitution_gain_mbb_per_hand=gain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--profile', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = Encoder()
    if args.profile is None:
        values, teacher, _ = equilibrium()
        source = 'lp'
    else:
        teacher = read_profile(args.profile)
        values = profile_values(teacher)
        source = 'autonomous'
    target = encoder.targets(teacher, values)
    for path in args.checkpoints:
        state = torch.load(path, weights_only=True)
        if state.get('teacher', 'lp') != source:
            raise ValueError(f'checkpoint teacher mismatch for {path}')
        model = NegamixNNUE(encoder.num_features, TYPES, ACTIONS, joint_input=False,
                            independent_chance=True).double()
        model.load_state_dict(state['model'])
        for row in audit(encoder, model, target):
            print(json.dumps(dict(teacher=source, seed=state['seed'], **row), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
