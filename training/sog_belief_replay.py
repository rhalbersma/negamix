"""Fit only the belief head on actual SoG actor replay. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from negamix_nnue import crelu, distribution_kl, masked_softmax
from published_poker_tree import Leduc
from sog_nnue_training import LeducNNUEInputs

SEEDS = (0, 42)
STAGES = (0, 128, 512)
ARCHIVE = Path('results/sog-trained-nnue')


def load(seed, stage):
    with gzip.open(ARCHIVE/f'seed-{seed}/nnue-{stage}.pt.gz', 'rb') as ckpt:
        return torch.load(ckpt, weights_only=False)


def replay(saved, kinds=('value', 'policy')):
    rows = [r for kind in kinds for r in saved[kind+'_replay']]
    obs = torch.tensor([r[0] for r in rows], dtype=torch.long)
    exact = torch.from_numpy(np.asarray([r[1] for r in rows]))
    return obs, exact


def posterior(chance, factors):
    mass = chance*factors[:, 0, :, None]*factors[:, 1, None, :]
    total = mass.sum(dim=(1, 2), keepdim=True)
    return mass/torch.where(total > 0., total, 1.)


def factors(raw, mask):
    clean = raw*mask
    total = clean.sum(dim=-1, keepdim=True)
    return clean/torch.where(total > 0., total, 1.)


def fit(model, inputs, saved, optimizer, rng, steps):
    obs, raw = replay(saved)
    mask = inputs.possible[obs]
    target = factors(raw, mask)
    supported = target.sum(dim=-1) > 0.
    with torch.no_grad():
        h = crelu(model.shared(model.accumulators(inputs.game.features)))[obs]
    begin = perf_counter()
    for _ in range(steps):
        ids = torch.from_numpy(rng.integers(len(obs), size=64))
        guess = masked_softmax(model.belief(h[ids]).reshape(-1, 2, 3), mask[ids])
        per_seat = distribution_kl(target[ids], guess)
        live = supported[ids]
        loss = per_seat[live].sum()/max(1, int(live.sum()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return dict(records=len(obs), supported_seat_targets=int(supported.sum()), seconds=perf_counter()-begin)


@torch.no_grad()
def heldout(model, inputs, saved):
    obs, raw = replay(saved)
    mask = inputs.possible[obs]
    target = factors(raw, mask)
    chance = inputs.chance[obs]
    expected = posterior(chance, target)
    live = expected.sum(dim=(1, 2)) > 0.
    h = crelu(model.shared(model.accumulators(inputs.game.features)))
    guess = masked_softmax(model.belief(h[obs]).reshape(-1, 2, 3), mask)
    estimate = posterior(chance, guess)
    tv = .5*(expected[live]-estimate[live]).abs().sum(dim=(1, 2))
    return dict(samples=int(live.sum()), joint_tv_mean=float(tv.mean()),
                joint_kl=float(distribution_kl(expected[live].flatten(1), estimate[live].flatten(1)).mean()))


def train(output):
    inputs = LeducNNUEInputs(Leduc())
    output.mkdir(parents=True, exist_ok=True)
    with (output/'fit.jsonl').open('x') as raw:
        for seed, other in (SEEDS, SEEDS[::-1]):
            rng = np.random.default_rng(seed)
            previous, head, adam = 0, None, None
            for stage in STAGES:
                saved = load(seed, stage)
                model = inputs.network().eval().requires_grad_(False)
                model.load_state_dict(saved['net'])
                model.belief.requires_grad_(True)
                if head is not None:
                    model.belief.load_state_dict(head)
                optimizer = torch.optim.Adam(model.belief.parameters(), lr=.001)
                if adam is not None:
                    optimizer.load_state_dict(adam)
                steps = 4*(stage-previous)
                row = dict(seed=seed, stage=stage, steps=steps)
                if steps:
                    validation = load(other, stage)
                    row['heldout_before'] = heldout(model, inputs, validation)
                    row.update(fit(model, inputs, saved, optimizer, rng, steps))
                    row['heldout_after'] = heldout(model, inputs, validation)
                for key, tensor in model.state_dict().items():
                    if not key.startswith('belief.'):
                        assert torch.equal(tensor, saved['net'][key]), key
                head, adam = model.belief.state_dict(), optimizer.state_dict()
                with gzip.open(output/f'head-{seed}-{stage}.pt.gz', 'wb') as stream:
                    torch.save(dict(head=head, adam=adam, rng=rng.bit_generator.state), stream)
                print(json.dumps(row), file=raw, flush=True)
                previous = stage


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.output)
