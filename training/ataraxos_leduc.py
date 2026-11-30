"""Exact-critic control for Ataraxos move training. SPDX-License-Identifier: BSL-1.0."""
import argparse
import copy
import csv
import json
from math import isfinite
from pathlib import Path
import resource
import time

from numba import njit
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_only import A, Game, chance
from neural_wide import save_atomic
from negamix_b import NegamixB, encode_public
from rnad_leduc import (full_behavior, infosets, log_policy, policy_for,
                        public_targets, regularized_tree)
from tabular_leduc import ranges_for, tree_arrays


@njit
def payoff_distributions(policy, children, counts, owner, terminal, deck):
    """Conditional distribution over terminal half-BB payoffs (-16 through 16)."""
    ranges = ranges_for(policy, children, counts, owner)
    subtree = np.zeros((len(owner), 3, 3, 33))
    result = np.zeros((len(owner), 3, 33))
    for h in range(len(owner) - 1, -1, -1):
        seat = owner[h]
        if seat == -1:
            for x in range(3):
                for y in range(3):
                    weight = deck[h, x, y]
                    if weight:
                        payoff = int(round(terminal[h, x, y] / weight))
                        subtree[h, x, y, payoff + 16] = weight
        elif seat == -2:
            for a in range(counts[h]):
                subtree[h] += subtree[children[h, a]]
        else:
            for r in range(3):
                denom = 0.
                for other in range(3):
                    x, y = (r, other) if seat == 0 else (other, r)
                    for a in range(counts[h]):
                        subtree[h, x, y] += policy[h, r, a] * subtree[children[h, a], x, y]
                    w = ranges[h, 1 - seat, other]
                    denom += w * deck[h, x, y]
                    for b in range(33):
                        index = b if seat == 0 else 32 - b
                        result[h, r, index] += w * subtree[h, x, y, b]
                if denom:
                    result[h, r] /= denom
    return result


class MoveNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.transform = nn.Linear(size, 256)
        self.hidden = nn.Linear(256, 64)
        self.output = nn.Linear(64, A + 33)

    def forward(self, features):
        features = self.transform(features).clamp(0, 1)
        out = self.output(self.hidden(features).clamp(0, 1))
        return out[..., :A], out[..., A:]


def filtered_mass(advantage, visits, behavior):
    joint = visits[:, None] * behavior
    scores = np.abs(advantage).ravel()
    order = np.argsort(scores)
    ordered_mass = np.cumsum(joint.ravel()[order])
    percentile = scores[order[np.searchsorted(ordered_mass, .75 * ordered_mass[-1])]]
    return joint * (np.abs(advantage) >= max(.01, percentile))


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    game = Game(16)
    features, legal = infosets(game)
    features = features.flatten(0, 1)
    law = np.broadcast_to(legal, (len(game.ids), 3, A)).reshape(-1, A).copy()
    mask = torch.from_numpy(law)
    rho = torch.from_numpy((law / law.sum(-1, keepdims=True)).astype('f'))
    tree = tree_arrays(game)
    decks = np.array([chance(board) for board in game.pub])
    integrated = args.architecture == 'negamix-b'
    public = encode_public(game) if integrated else None
    observation = public if integrated else features
    model = NegamixB() if integrated else MoveNet(features.shape[-1])
    ema = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    with np.load(args.nash) as ref:
        nash = ref['x'], ref['y']
    params = sum(p.numel() for p in model.parameters())
    start, updates, elapsed = 0, 0, 0.
    league, reports = [], []
    cfg = {k: v for k, v in vars(args).items() if k not in ('output', 'resume', 'steps', 'report', 'nash', 'nash_target')}
    if args.resume:
        saved = torch.load(args.output / 'resume.pt', weights_only=False)
        saved['config'].setdefault('architecture', 'information')
        assert saved['config'] == cfg
        start, updates, elapsed = (saved[k] for k in ('step', 'updates', 'elapsed'))
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']
        reports = saved['reports']
        for step in reports:
            with np.load(args.output / f'league_{step}.npz') as past:
                league.extend([(past['x'], past['y']), (past['ivey0'], past['ivey1'])])
        path = args.output / 'results.csv'
        lines = path.read_text().splitlines()
        path.write_text('\n'.join([lines[0], *[x for x in lines[1:] if int(x.split(',')[0]) < start]])+'\n')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(cfg, indent=2))
    clock = time.perf_counter()
    with (args.output / 'results.csv').open('a', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        if not args.resume:
            writer.writerow(['step', 'policy_ivey', 'policy_nash_loss', 'ema_ivey', 'ema_nash_loss',
                             'hands', 'gradient_updates', 'seconds', 'parameters', 'peak_rss_kib', 'league'])
        for step in range(start, args.steps + 1):
            with torch.no_grad():
                raw = model(observation)[0].reshape(-1, A).numpy().astype(np.float64)
                behavior = policy_for(raw, law)
            p = full_behavior(game, behavior.reshape(-1, 3, A))
            if step % args.report == 0 or step in (start, args.steps):
                current, _, _ = game.metrics(p, nash, [])
                with torch.no_grad():
                    evaluation = policy_for(ema(observation)[0].reshape(-1, A).numpy().astype(np.float64), law)
                scores, plans, ivey = game.metrics(full_behavior(game, evaluation.reshape(-1, 3, A)),
                                                   nash, league)
                wall = elapsed + time.perf_counter() - clock
                writer.writerow([step, current['ivey'], current['nash_loss'], scores['ivey'],
                                 scores['nash_loss'], 0, updates, wall, params,
                                 resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, json.dumps(scores['league'])])
                stream.flush()
                print(step, round(current['ivey'], 4), round(scores['ivey'], 4), flush=True)
                state = dict(step=step, updates=updates, elapsed=wall, model=model.state_dict(),
                             ema=ema.state_dict(), optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                             reports=reports.copy(), config=cfg)
                save_atomic(args.output / 'resume.pt', lambda f: torch.save(state, f))
                if not (args.output / f'checkpoint_{step}.pt').exists():
                    save_atomic(args.output / f'checkpoint_{step}.pt', lambda f: torch.save(state, f))
                if not (args.output / f'league_{step}.npz').exists():
                    save_atomic(args.output / f'league_{step}.npz', lambda f: np.savez_compressed(
                        f, x=plans[0], y=plans[1], ivey0=ivey[0], ivey1=ivey[1]))
                reports.append(step)
                league.extend([plans, ivey])
                if args.nash_target is not None and current['nash_loss'] <= args.nash_target:
                    break
            if step == args.steps:
                break
            q, reach, continuation, ranges = regularized_tree(p, p, log_policy(p), *tree, game.term, decks, 0.)
            q = q[game.ids].reshape(-1, A)
            advantage = q - (q * behavior).sum(-1, keepdims=True)
            mass = filtered_mass(advantage, reach[game.ids].ravel(), behavior)
            if integrated:
                public_value, cfv, posterior, _ = public_targets(game, decks, continuation, ranges)
                joint = posterior.reshape(-1, 3, 3)
                rank_mass = torch.stack((joint.sum(-1), joint.sum(-2)), dim=1)
                selected = np.flatnonzero(mass.reshape(-1, 3, A).sum((1, 2)) > 0)
                batch_size = 128
            else:
                target = payoff_distributions(p, *tree, game.term, decks)[game.ids].reshape(-1, 33)
                target = torch.from_numpy(target.astype('f'))
                selected = np.flatnonzero(mass.sum(-1) > 0)
                batch_size = 384
            schedule = 1 + step / args.window
            alpha = args.alpha if args.constant_alpha else args.alpha / schedule ** .3
            optimizer.param_groups[0]['lr'] = (args.lr if args.constant_lr
                                                else max(.05 * args.lr, args.lr / schedule ** 1.1))
            old, advantage, mass = (torch.from_numpy(x.astype('f'))
                                    for x in (behavior, advantage, mass))
            for group in np.array_split(rng.permutation(selected), max(1, int(np.ceil(len(selected) / batch_size)))):
                if not len(group):
                    continue
                if integrated:
                    policy, values, cfv_pred, log_belief = model(public.subset(group))
                    batch = (3 * group[:, None] + np.arange(3)).ravel()
                    policy = policy.reshape(-1, A)
                else:
                    batch = group
                    policy, values = model(features[batch])
                log_p = policy.masked_fill(~mask[batch], -1e9).log_softmax(-1)
                probabilities = log_p.exp()
                old_p = old[batch]
                ratio = probabilities / old_p.clamp_min(1e-30)
                adv = advantage[batch]
                surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
                weights = mass[batch]
                visits = weights.sum(-1)
                behavior_kl = (probabilities * (log_p - old_p.clamp_min(1e-30).log())).sum(-1)
                magnet_kl = (probabilities * (log_p - rho[batch].clamp_min(1e-30).log())).sum(-1)
                policy_loss = (visits * (.1 * behavior_kl + alpha * magnet_kl)).sum()
                policy_loss -= (weights * surrogate).sum()
                if integrated:
                    cfv_error = (.5 * rank_mass[group] * (cfv_pred - cfv[group]).square()).sum((1, 2))
                    belief_loss = -(posterior[group] * log_belief).sum(-1)
                    state_loss = (values - public_value[group]).square() + 2 * cfv_error + .1 * belief_loss
                    value_term = (visits.reshape(-1, 3).sum(-1) * state_loss).sum()
                else:
                    value_loss = -(target[batch] * F.log_softmax(values, dim=-1)).sum(-1)
                    value_term = (visits * value_loss).sum()
                loss = (policy_loss + value_term) / visits.sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .267)
                optimizer.step()
                updates += 1
            with torch.no_grad():
                for old, new in zip(ema.parameters(), model.parameters()):
                    old.lerp_(new, .001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nash', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--report', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--window', type=float, default=100.)
    parser.add_argument('--constant-lr', action='store_true')
    parser.add_argument('--constant-alpha', action='store_true')
    parser.add_argument('--architecture', choices=['information', 'negamix-b'], default='information')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--nash-target', type=float)
    args = parser.parse_args()
    if args.nash_target is not None and (not isfinite(args.nash_target) or args.nash_target < 0):
        parser.error('Nash target must be finite and nonnegative')
    if min(args.steps, args.report, args.lr, args.window) <= 0 or args.alpha < 0:
        parser.error('positive budget, report interval, learning rate and time scale are required')
    run(args)


if __name__ == '__main__':
    main()
