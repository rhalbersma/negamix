# SPDX-License-Identifier: BSL-1.0
"""Frozen-teacher three-headed NNUE for cash-game Mia."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from mia import PROBABILITIES, START, TOP, Turn, best_response_interval, equilibrium, profile_values, states
from mia_cfr import sender_flow, sender_q
from negamix_nnue import NegamixNNUE, playing_loss
from mia_units import BB_PER_CASH_UNIT, MBB_PER_CASH_UNIT

TYPES, ACTIONS = TOP+1, TOP+2


class Encoder:
    """The dice rank indexes shared outputs. Every input feature is public."""

    def __init__(self):
        tokens = {}
        self.rows, features, masks, self.roller, self.receiver = [], [], [], {}, {}
        for key in states():
            turn = Turn(*key)
            for j in range(turn.throws):
                self.roller[key, j] = len(self.rows)
                self.rows.append((key, j, None))
                for m in range(turn.first, TOP+1):
                    self.receiver[key, j, m] = len(self.rows)
                    self.rows.append((key, j, m))
        for (c, n), j, m in self.rows:
            role = int(m is not None)
            legal = np.zeros(ACTIONS, dtype=bool)
            if role:
                legal[:1+int(m != TOP)] = True
            else:
                legal[c+1:TOP+1] = True
                legal[-1] = j+1 < n
            masks.append(legal)
            for perspective in range(2):
                fields = dict(previous=c, budget=n, throw=j+1, claim=m,
                              active=role, perspective=perspective,
                              claim_role=(m, perspective), previous_role=(c, perspective))
                features.extend(tokens.setdefault((name, value), len(tokens))
                                for name, value in fields.items())
        self.indices = torch.tensor(features).reshape(len(self.rows), 2, -1)
        self.legal = torch.tensor(np.asarray(masks))
        self.types = torch.ones((len(self.rows), 2, TYPES), dtype=torch.bool)
        self.types[:, 1, 1:] = False
        self.compatibility = self.types.to(torch.float64)
        self.num_features = len(tokens)
        self.roller_indices = torch.tensor(list(self.roller.values()))
        self.receiver_indices = torch.tensor(list(self.receiver.values()))

    def forward(self, model, ids, ranges=None):
        bags = self.indices[ids]
        w = bags.shape[-1]
        features = SimpleNamespace(indices=bags.flatten(), offsets=torch.arange(0, bags.numel()+1, w))
        c = self.compatibility[ids]
        return model(features, (c[:, 0], c[:, 1]), self.types[ids], self.legal[ids],
                     ranges=ranges, need_joint=False)

    def decode(self, probabilities):
        profile = {}
        for key in states():
            turn = Turn(*key)
            p = np.zeros((turn.throws, TYPES, turn.claims+1))
            d = np.zeros((turn.throws, turn.claims))
            for j in range(turn.throws):
                row = probabilities[self.roller[key, j], 0].numpy()
                p[j, :, :-1] = row[:, turn.first:TOP+1]
                p[j, :, -1] = row[:, -1]
                for i, m in enumerate(range(turn.first, TOP+1)):
                    d[j, i] = probabilities[self.receiver[key, j, m], 1, 0, 0].item()
            profile[key] = (p, d)
        return profile

    def beliefs(self, profile):
        out = torch.zeros_like(self.compatibility)
        out[:, 1, 0] = 1
        out[self.roller_indices, 0] = torch.tensor(PROBABILITIES)
        for key, (p, _) in profile.items():
            turn = Turn(*key)
            flux, _, signals = sender_flow(p, turn.challenge(), PROBABILITIES)
            for j, i in zip(*np.nonzero(signals)):
                row = self.receiver[key, j, turn.first+i]
                out[row, 0] = torch.from_numpy(flux[j, :, i]/signals[j, i])
        return out

    def targets(self, profile, values):
        belief = self.beliefs(profile)
        policy = torch.zeros((len(self.rows), 2, TYPES, ACTIONS), dtype=torch.float64)
        value = torch.zeros_like(belief)
        vw = self.types.to(torch.float64)
        for key, (p, d) in profile.items():
            turn = Turn(*key)
            contest, continuation = turn.challenge(), turn.continuation(values)
            q = sender_q(p, np.stack((d, 1-d), axis=-1), contest, continuation, PROBABILITIES)
            v = np.sum(p*q, axis=-1)
            for j in range(turn.throws):
                row = self.roller[key, j]
                policy[row, 0, :, turn.first:TOP+1] = torch.from_numpy(p[j, :, :-1])
                policy[row, 0, :, -1] = torch.from_numpy(p[j, :, -1])
                value[row, 0] = torch.from_numpy(v[j])
                value[row, 1, 0] = -(PROBABILITIES @ v[j])
                for i, m in enumerate(range(turn.first, TOP+1)):
                    row = self.receiver[key, j, m]
                    policy[row, 1, 0, :2] = torch.tensor([d[j, i], 1-d[j, i]], dtype=torch.float64)
                    v0 = d[j, i]*contest[:, i]+(1-d[j, i])*continuation[j, i]
                    value[row, 0] = torch.from_numpy(v0)
                    value[row, 1, 0] = -(belief[row, 0] @ value[row, 0])
                    vw[row, 1, 0] = belief[row, 0].sum() > 0
        pw = policy.sum(-1)
        return SimpleNamespace(belief=belief, policy=policy, value=value,
                               bw=(belief[:, 0].sum(-1) > 0).to(torch.float64), vw=vw, pw=pw)


def forward_chunks(encoder, model, ranges):
    ids = torch.arange(len(encoder.rows))
    chunks = [encoder.forward(model, batch, None if ranges is None else ranges[batch])
              for batch in ids.split(256)]
    return {key: torch.cat([chunk[key] for chunk in chunks])
            for key in ('policy', 'values', 'learned_ranges')}


@torch.no_grad()
def deployment_outputs(encoder, model, target, *, include_learned=True):
    snapshot = forward_chunks(encoder, model, target.belief)
    own = encoder.beliefs(encoder.decode(snapshot['policy']))
    out = {'teacher': snapshot, 'own': forward_chunks(encoder, model, own)}
    if include_learned:
        out['learned'] = forward_chunks(encoder, model, None)
    return out


@torch.no_grad()
def evaluate(encoder, model, targets, rational=False):
    results = {}
    for label, out in deployment_outputs(encoder, model, targets).items():
        profile = encoder.decode(out['policy'])
        lo, hi = best_response_interval(profile, exact=rational)
        value = torch.sum((out['values']-targets.value).square()*targets.vw)/targets.vw.sum()
        tv = 0.5*(out['policy']-targets.policy).abs().sum(-1)
        belief_tv = 0.5*(out['learned_ranges'][:, 0]-targets.belief[:, 0]).abs().sum(-1)
        results[label] = dict(exploitability=float((hi-lo)/2), interval=[float(lo), float(hi)],
                              policy_tv=float((tv*targets.pw).sum()/targets.pw.sum()),
                              value_rmse=float(value.sqrt()),
                              belief_tv=float((belief_tv*targets.bw).sum()/targets.bw.sum()))
    return results


def loss_for(encoder, model, ids, target, exact_beliefs=True, *, out=None):
    if out is None:
        out = encoder.forward(model, ids, target.belief[ids] if exact_beliefs else None)
    # With exact inputs, out['factors'] describes the override rather than
    # the prediction. Compatibility is a support mask in this game.
    out['factors'] = tuple(out['learned_ranges'].unbind(dim=1))
    return playing_loss(out, None, target.value[ids], target.policy[ids],
                        target.bw[ids], target.vw[ids], target.pw[ids],
                        target_factors=target.belief[ids])


def read_profile(path):
    with np.load(path, allow_pickle=False) as data:
        return {(c, n): (data[f'{c}_{n}_roller'], data[f'{c}_{n}_receiver']) for c, n in states()}


def in_report_units(contexts):
    return {name: dict(exploitability_mbb_per_hand=MBB_PER_CASH_UNIT*row['exploitability'],
                       interval_bb=[BB_PER_CASH_UNIT*x for x in row['interval']],
                       policy_tv=row['policy_tv'], belief_tv=row['belief_tv'],
                       value_rmse_bb=BB_PER_CASH_UNIT*row['value_rmse'])
            for name, row in contexts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=2048)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--profile', type=Path, help='frozen autonomous tabular realization average')
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = Encoder()
    if args.profile is None:
        values, teacher, _ = equilibrium()
        teacher_name = 'lp'
    else:
        teacher = read_profile(args.profile)
        values = profile_values(teacher)
        teacher_name = 'autonomous'
    target = encoder.targets(teacher, values)
    lo, hi = best_response_interval(teacher, exact=True)
    print(json.dumps(dict(kind='teacher', teacher=teacher_name, opening_value_bb=BB_PER_CASH_UNIT*values[START],
                          interval_bb=[BB_PER_CASH_UNIT*float(lo), BB_PER_CASH_UNIT*float(hi)],
                          exploitability_mbb_per_hand=MBB_PER_CASH_UNIT*float((hi-lo)/2),
                          public_rows=len(encoder.rows), features=encoder.num_features)), flush=True)
    for seed in (0, 42):
        rng = torch.Generator().manual_seed(seed)
        model = NegamixNNUE(encoder.num_features, TYPES, ACTIONS, joint_input=False,
                            independent_chance=True).double().initialize(30000+seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        started = perf_counter()
        seconds = 0.
        for step in range(args.steps+1):
            if step in (0, 128, 512, 1024, args.steps):
                seconds += perf_counter()-started
                row = dict(kind='fit', teacher=teacher_name, seed=seed, adam_steps=step, fit_seconds=seconds,
                           parameter_count=sum(p.numel() for p in model.parameters()),
                           contexts=in_report_units(evaluate(encoder, model, target, rational=step == args.steps)),
                           process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                print(json.dumps(row), flush=True)
                if args.save:
                    args.save.mkdir(parents=True, exist_ok=True)
                    torch.save(dict(model=model.state_dict(), adam=optimizer.state_dict(),
                                    seed=seed, step=step, rng=rng.get_state(), teacher=teacher_name),
                               args.save/f'mia-{seed}-{step}.pt')
                started = perf_counter()
            if step == args.steps:
                break
            def sample(rows):
                return rows[torch.randint(len(rows), (96,), generator=rng)]
            ids = torch.cat((sample(encoder.roller_indices), sample(encoder.receiver_indices)))
            loss, _ = loss_for(encoder, model, ids, target)
            optimizer.param_groups[0]['lr'] = .002/(1+3*step/max(1, args.steps))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == '__main__':
    main()
