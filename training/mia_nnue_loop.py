# SPDX-License-Identifier: BSL-1.0
"""Mia Phase B–E with exact local updates and LP-free learned continuations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mia import PROBABILITIES, Turn, best_response_interval, states
from mia_autonomous import Learner
from mia_cfr import sender_flow
from mia_nnue import ACTIONS, TYPES, Encoder, evaluate, forward_chunks, loss_for
from negamix_nnue import NegamixNNUE, distribution_kl, weighted_mean


def model_for(encoder, seed):
    return NegamixNNUE(encoder.num_features, TYPES, ACTIONS, joint_input=False,
                       independent_chance=True).double().initialize(seed)


def batches(encoder, rng, count):
    for _ in range(count):
        yield torch.cat([rows[torch.randint(len(rows), (96,), generator=rng)]
                         for rows in (encoder.roller_indices, encoder.receiver_indices)])


@torch.no_grad()
def proposal(loop, encoder, playing, separate, prior, phase):
    if phase == 'B':
        return
    if phase in ('C', 'D'):
        prediction = forward_chunks(encoder, separate, prior)
    else:
        prediction = forward_chunks(encoder, playing, None)
    for key, (p, d) in encoder.decode(prediction['policy']).items():
        loop.tables[key][0][:] = p
        loop.tables[key][1][:] = np.stack((d, 1-d), axis=-1)


def snapshot_values(profile):
    values = {}
    for key in states():
        turn = Turn(*key)
        p, d = profile[key]
        _, challenged, mass = sender_flow(p, turn.challenge(), PROBABILITIES)
        values[key] = float(np.sum(d*challenged+(1-d)*mass*turn.continuation(values)))
    return values


def exploit(profile):
    lo, hi = best_response_interval(profile)
    return float((hi-lo)/2)


def run(phase, seed, fits, steps, save):
    rng = torch.Generator().manual_seed(seed)
    encoder = Encoder()
    learner = Learner('bh', 'depth-first')
    playing = model_for(encoder, 30000+seed)
    separate = model_for(encoder, 31000+seed) if phase in ('C', 'D') else None
    playing_adam = torch.optim.Adam(playing.parameters(), lr=.001)
    proposal_adam = torch.optim.Adam(separate.parameters(), lr=.001) if separate is not None else None
    prior = encoder.beliefs(learner.profiles(False))
    prior[encoder.receiver_indices, 0] = 0.
    elapsed = 0.
    for fit in range(fits+1):
        started = perf_counter()
        if fit:
            proposal(learner, encoder, playing, separate, prior, phase)
            learner.step(fit*17)
        current = learner.profiles(False)
        average = learner.profiles(True)
        strategy = current if phase == 'E' else average
        values = snapshot_values(strategy)
        snapshot = encoder.targets(strategy, values)
        if fit:
            current_target = encoder.targets(current, values) if separate is not None else None
            for ids in batches(encoder, rng, steps):
                if separate is not None:
                    out = encoder.forward(separate, ids, prior[ids])
                    loss = weighted_mean(distribution_kl(current_target.policy[ids], out['policy']),
                                         current_target.pw[ids])
                    proposal_adam.zero_grad()
                    loss.backward()
                    proposal_adam.step()
                loss, _ = loss_for(encoder, playing, ids, snapshot, exact_beliefs=phase in ('B', 'C'))
                playing_adam.zero_grad()
                loss.backward()
                playing_adam.step()
            lr = .001/(1+3*fit/fits)
            for opt in (playing_adam, proposal_adam):
                if opt is not None:
                    opt.param_groups[0]['lr'] = lr
        elapsed += perf_counter()-started
        if fit in (0, 1, 4, 8, 16, fits):
            print(json.dumps(dict(phase=phase, seed=seed, fit=fit, rounds=fit*17, adam_steps=fit*steps,
                                  proposal_adam_steps=fit*steps if separate is not None else 0,
                                  update_seconds=elapsed, current_exploitability=exploit(current),
                                  average_exploitability=exploit(average),
                                  contexts=evaluate(encoder, playing, snapshot, rational=fit == fits),
                                  guard_choices=np.sum(list(learner.accepted.values()), axis=0).tolist()),
                             allow_nan=False), flush=True)
    if save:
        torch.save(dict(model=playing.state_dict(), adam=playing_adam.state_dict(),
                        proposal=None if separate is None else separate.state_dict(),
                        proposal_adam=None if separate is None else proposal_adam.state_dict(),
                        tables=learner.tables, clocks=learner.clocks, values=learner.values,
                        accounts=learner.account, fit=fits, rng=rng.get_state(), seed=seed, phase=phase),
                   save/f'mia-{phase}-{seed}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phases', nargs='+', choices=tuple('BCDE'), default=list('BCDE'))
    parser.add_argument('--fits', type=int, default=16)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    warm = Learner('bh', 'depth-first')
    warm.step(1)
    for phase in args.phases:
        for seed in (0, 42):
            run(phase, seed, args.fits, args.steps, args.save)


if __name__ == '__main__':
    main()
