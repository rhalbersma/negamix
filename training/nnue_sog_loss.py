# SPDX-License-Identifier: BSL-1.0
"""Explicit loss reductions and counterfactual-value units for the NNUE study."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from negamix_nnue import distribution_kl, weighted_mean
from nnue_loop import PlayingFitter


@dataclass(frozen=True)
class Objective:
    policy_reduction: str = 'row-mean'
    value_target: str = 'conditional'
    huber_delta: float = 1.0


FORMULATIONS = {
    'negamix': Objective(),
    'sog': Objective('public-sum', 'cfv'),
    'sum-only': Objective('public-sum'),
    'cfv-only': Objective(value_target='cfv'),
}
# All coefficient tuples are in belief, policy, value order.
WEIGHTS = {
    'policy': (0., 1., 0.),
    'equal': (1., 1., 1.),
    'sog-inspired': (1., .01, 1.),
    'policy10': (1., 10., 1.),
    'sog-pv': (0., .01, 1.),
    'sog-pv-unsupervised': (0., .01, 1.),
}


def terms(out, target, objective):
    predicted, factors = out['joint'], out['factors']
    if factors is None:
        belief_kl = distribution_kl(target['joint'].flatten(1), predicted.flatten(1))
    else:
        target_factors = target['belief_factors']
        if target_factors is None:
            b = target['joint']
            target_factors = torch.stack((b.sum(dim=2), b.sum(dim=1)), dim=1)
        belief_kl = sum(distribution_kl(b, p) for b, p in zip(target_factors.unbind(1), factors))
    belief = weighted_mean(belief_kl, target['belief_weight'])

    row_kl = distribution_kl(target['policy'], out['policy'])
    policy_weight = target['policy_weight']
    if objective.policy_reduction == 'public-sum':
        policy = (row_kl * policy_weight).sum(dim=(1, 2)).mean()
    else:
        policy = weighted_mean(row_kl, policy_weight)

    pred, label = out['values'], target['values']
    if objective.value_target == 'cfv':
        mass = target['cf_mass']
        pred, label = pred * mass, label * mass
    huber = F.huber_loss(pred, label, reduction='none', delta=objective.huber_delta)
    value = weighted_mean(huber, target['value_weight'])
    return dict(belief=belief, policy=policy, value=value)


class StudyFitter(PlayingFitter):
    def __init__(self, game, net, setup, objective, arm):
        super().__init__(game, net, setup)
        self.objective = objective
        self.weights = dict(zip(('belief', 'policy', 'value'), WEIGHTS[arm]))
        self.exact_ranges = arm in ('policy', 'sog-pv')

    def losses(self, tensors):
        net, inputs = self.net, self.game.features
        context = (inputs, tensors['compatibility'], tensors['type_mask'], tensors['legal'])
        exact = self.exact_ranges or self.setup.phase in ('A', 'B', 'C')
        out = net(*context, tensors['ranges'] if exact else None, need_joint=False)
        if exact:
            learned = net(*context, need_joint=False)
            out = dict(out, joint=learned['joint'], factors=learned['factors'])
        components = terms(out, tensors, self.objective)
        total = sum(weight * components[name] for name, weight in self.weights.items())
        return total, components, out

    def interference(self, tensors):
        report = super().interference(tensors)
        report['weighted_loss'] = {k: self.weights[k] * v for k, v in report['loss'].items()}
        for name in ('trunk', 'strategic'):
            report[name]['weighted_grad_norm'] = {
                k: self.weights[k] * v for k, v in report[name]['grad_norm'].items()
            }
        return report
