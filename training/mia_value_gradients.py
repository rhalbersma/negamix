# SPDX-License-Identifier: BSL-1.0
"""Measure loss competition on the actual stratified Mia Phase A batches."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch

from mia import profile_values
from mia_nnue import Encoder, loss_for, read_profile
from mia_value_phase_a import network


def measure(encoder, model, target, seed, batches=8, policy_reduction="mean"):
    generator = torch.Generator().manual_seed(seed)
    groups = {
        'public_trunk': (*model.transform.parameters(), model.transform_bias, *model.shared.parameters()),
        'strategic_trunk': tuple(model.strategic.parameters()),
    }
    for batch in range(batches):
        ids = torch.cat([pool[torch.randint(len(pool), (96,), generator=generator)]
                         for pool in (encoder.roller_indices, encoder.receiver_indices)])
        _, losses = loss_for(encoder, model, ids, target)
        if policy_reduction == 'public_sum':
            losses['policy'] = losses['policy']*target.pw[ids].sum()/len(ids)
        for group, parameters in groups.items():
            gradients = {}
            for name, loss in losses.items():
                values = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
                gradients[name] = torch.cat([(torch.zeros_like(p) if v is None else v).flatten()
                                             for p, v in zip(parameters, values, strict=True)])
            norms = {key: v.norm().item() for key, v in gradients.items()}
            cosine = {f'{a}_{b}': torch.dot(gradients[a], gradients[b]).item()/(norms[a]*norms[b])
                      if norms[a] and norms[b] else None for a, b in combinations(gradients, 2)}
            yield dict(batch=batch, group=group, norms=norms, cosine=cosine,
                       losses={key: value.item() for key, value in losses.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = Encoder()
    profile = read_profile(args.profile)
    target = encoder.targets(profile, profile_values(profile))
    for path in args.checkpoints:
        saved = torch.load(path, weights_only=True)
        seed = saved['seed']
        for step in (0, saved['step']):
            model = network(encoder, saved.get('width', 64), seed)
            if step:
                model.load_state_dict(saved['model'])
            for row in measure(encoder, model, target, seed):
                print(json.dumps(dict(seed=seed, adam_steps=step, **row), allow_nan=False))


if __name__ == '__main__':
    main()
