# SPDX-License-Identifier: BSL-1.0
"""Controlled scalar fits of the 61 Mia entry values on frozen features."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from mia import PROBABILITIES, profile_values, states
from mia_nnue import Encoder, read_profile
from mia_units import MBB_PER_CASH_UNIT
from mia_value_phase_a import network


def error(prediction, target):
    delta = (prediction-target).abs()*MBB_PER_CASH_UNIT
    return dict(mean_entry_error_mbb=delta.mean().item(), max_entry_error_mbb=delta.max().item())


def train_table(target, steps):
    value = torch.zeros_like(target, requires_grad=True)
    optimizer = torch.optim.Adam([value], lr=.002)
    for step in range(steps):
        optimizer.param_groups[0]['lr'] = .002/(1+3*step/steps)
        optimizer.zero_grad()
        torch.nn.functional.huber_loss(value, target).backward()
        optimizer.step()
    return value.detach()


def linear_readout(design, target):
    # Fixed tolerance makes the rank and leave-one-out check reproducible.
    return torch.linalg.lstsq(design, target, rcond=1e-10, driver='gelsd')


@torch.no_grad()
def measure(encoder, model, target, reference):
    ids = torch.tensor([encoder.roller[key, 0] for key in states()])
    out = encoder.forward(model, ids, target.belief[ids])
    chance = torch.from_numpy(PROBABILITIES)
    existing = out['values'][:, 0] @ chance
    latent = out['strategic_latent']
    design = torch.cat((latent, torch.ones_like(latent[:, :1])), dim=1)
    start = perf_counter()
    scalar = linear_readout(design, reference)
    elapsed = perf_counter()-start
    held_out = []
    for i in range(len(design)):
        mask = torch.arange(len(design)) != i
        fit = linear_readout(design[mask], reference[mask])
        held_out.append(design[i] @ fit.solution)
    return dict(integrated=error(existing, reference),
                direct_scalar=error(design @ scalar.solution, reference),
                leave_one_out_scalar=error(torch.stack(held_out), reference),
                scalar_rank=scalar.rank.item(), scalar_columns=design.shape[1],
                scalar_fit_seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    profile = read_profile(args.profile)
    values = profile_values(profile)
    reference = torch.tensor([values[key] for key in states()], dtype=torch.float64)
    encoder = Encoder()
    target = encoder.targets(profile, values)
    start = perf_counter()
    table = train_table(reference, 2048)
    print(json.dumps(dict(kind='table', entries=len(reference), steps=2048,
                          exact=error(reference, reference), learned=error(table, reference),
                          seconds=perf_counter()-start)), flush=True)
    for path in args.checkpoints:
        saved = torch.load(path, weights_only=True)
        model = network(encoder, saved.get('width', 64), saved['seed'])
        model.load_state_dict(saved['model'])
        print(json.dumps(dict(kind='readout', seed=saved['seed'], steps=saved['step'],
                              objective=saved.get('objective', 'joint'),
                              value_weight=saved.get('value_weight', 1.),
                              **measure(encoder, model, target, reference))), flush=True)


if __name__ == '__main__':
    main()
