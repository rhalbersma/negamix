"""Measure strategic targets and neural projection separately. BSL-1.0."""
import argparse
import csv
import copy
import json
from pathlib import Path

import numpy as np
from scipy.special import rel_entr
import torch

from negamix_b import NegamixB, encode_public
from neural_only import Game, chance
from neural_wide import Net
from supervised_leduc import lp_behavior
from tabular_leduc import critic, measure, mmd_step, realization, sequence_arrays, tree_arrays


def archived_model(directory, epoch, model):
    model.load_state_dict(torch.load(directory / f'epoch_{epoch}.pt', weights_only=True))
    return model


def evaluate(game, model, arm, public):
    if arm == 'baseline':
        return game.policy(model)
    lookup = np.full(game.N, -1)
    lookup[game.ids] = np.arange(len(game.ids))

    def forward(index, features, mass, legal, joint):
        logits, value, cfv, _ = model(public.subset(lookup[index]), arm, joint.flatten(1))
        return value, cfv, logits

    return game.policy(model, forward, condition_on_joint=True)


def frozen_target(game, model, magnet, arm, public, tau):
    p, ranges, features, mass, legal, joint = evaluate(game, model, arm, public)
    ids = game.ids
    with torch.no_grad():
        if arm == 'baseline':
            f, m, ma = [torch.from_numpy(x[ids]) for x in (features, mass.astype('f'), legal)]
            logits = magnet(f, m, ma)[2]
        else:
            logits = magnet(public, arm, torch.from_numpy(joint[ids].astype('f')).flatten(1))[0]
        anchor = p.copy()
        anchor[ids] = logits.softmax(-1).numpy()
    _, target = game.targets(p, ranges, mass, legal, .25, tau, anchor)
    return p, target, ranges


def probabilities(model, public):
    with torch.no_grad():
        p = model(public)[0].softmax(-1).numpy().astype(np.float64)
    legal = public.legal.numpy()[:, None, :]
    p = .99999 * p + .00001 * legal / legal.sum(-1, keepdims=True)
    return p / p.sum(-1, keepdims=True)


def score(game, p, nash):
    metrics, _, _ = game.metrics(p, nash, [])
    return metrics['ivey'], metrics['nash_loss']


def scan(args, game, public, nash):
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['arm', 'epoch', 'before_ivey', 'target_ivey', 'projected_ivey',
                         'before_nash', 'target_nash', 'projected_nash', 'projected_target_kl'])
        for arm in args.arms:
            directory = args.archive / arm
            configuration = json.loads((directory / 'config.json').read_text())
            model = Net(64) if arm == 'baseline' else NegamixB(len(public.vocabulary))
            magnet = Net(64) if arm == 'baseline' else NegamixB(len(public.vocabulary))
            rows = json.loads((directory / 'results.json').read_text())
            for old, new in zip(rows, rows[1:]):
                epoch = old['epoch']
                archived_model(directory, epoch, model)
                archived_model(directory, epoch // 5 * 5, magnet)
                before, target, _ = frozen_target(game, model, magnet, arm, public, old['tau'])
                projected = evaluate(game, archived_model(directory, new['epoch'], model), arm, public)[0]
                b, bn = score(game, before, nash)
                t, tn = score(game, target, nash)
                p, pn = score(game, projected, nash)
                assert abs(b - old['ivey']) < 1e-5 and abs(p - new['ivey']) < 1e-5
                kl = rel_entr(target[game.ids], projected[game.ids]).sum(-1).mean()
                writer.writerow([configuration['arm'], epoch, b, t, p, bn, tn, pn, kl])
            stream.flush()


def fit(args, game, public, nash):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ids = game.ids
    model = NegamixB(len(public.vocabulary))
    if args.initial_weights:
        model.load_state_dict(torch.load(args.initial_weights, weights_only=True))
    lr = args.lr if args.lr is not None else (.001 if args.mode == 'nash' else .0005)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    legal = public.legal.numpy()
    if args.mode == 'nash':
        policy, reach = lp_behavior(game, nash)
        target = policy[ids]
        weights = np.where(reach[ids] > 1e-8, np.maximum(.05, reach[ids]), 0)
    else:
        directory = args.archive / 'joint'
        archived_model(directory, args.epoch, model)
        magnet = archived_model(directory, args.epoch // 5 * 5, NegamixB(len(public.vocabulary)))
        tau = .1 / (1 + args.epoch / 100) ** .3
        _, target, _ = frozen_target(game, model, magnet, 'joint', public, tau)
        target = target[ids]
        weights = np.ones_like(target[..., 0])
    expanded = np.zeros((game.N, 3, legal.shape[-1]))
    tgt, weight = (torch.from_numpy(x.astype('f')) for x in (target, weights))
    best = np.inf
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['step', 'ivey', 'nash_loss', 'weighted_target_kl'])
        for step in range(args.steps + 1):
            if step % args.report == 0 or step == args.steps:
                p = probabilities(model, public)
                expanded[ids] = p
                ivey, loss = score(game, expanded, nash)
                kl = (rel_entr(target, p).sum(-1) * weights).sum() / weights.sum()
                writer.writerow([step, ivey, loss, kl])
                print(args.mode, step, round(ivey, 3), float(kl), flush=True)
                stream.flush()
                if ivey < best:
                    best = ivey
                    torch.save(model.state_dict(), args.output.with_suffix('.best.pt'))
            if step == args.steps:
                break
            batch = rng.choice(len(ids), 512, replace=False)
            logits = model(public.subset(batch))[0]
            ce = -(tgt[batch] * logits.log_softmax(-1)).sum(-1)
            loss = (ce * weight[batch]).sum() / weight[batch].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def tabular(args, game, public, nash):
    directory = args.archive / 'joint'
    model = archived_model(directory, args.epoch, NegamixB(len(public.vocabulary)))
    policy = evaluate(game, model, 'joint', public)[0]
    magnet = archived_model(directory, args.epoch // 5 * 5, NegamixB(len(public.vocabulary)))
    with torch.no_grad():
        reference = policy.copy()
        reference[game.ids] = magnet(public)[0].softmax(-1).numpy()
    tree = tree_arrays(game)
    decks = np.array([chance(b) for b in game.pub])
    seq = [sequence_arrays(group) for group in game.groups]
    mappings = []
    for rows, group in zip(seq, game.groups):
        histories = np.array([h for _, _, h in group])
        entries = []
        for action in range(policy.shape[-1]):
            idx = rows[:, action + 1]
            valid = idx >= 0
            entries.append((idx[valid, None] + np.arange(3), histories[valid]))
        mappings.append(entries)
    plans_in = [np.zeros(n) for n in game.seq]
    accumulated = [np.zeros(n) for n in game.seq]
    archive = args.output.with_suffix('')
    archive.mkdir(parents=True, exist_ok=False)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['step', 'ivey', 'nash_loss', 'average_ivey', 'average_nash'])
        for step in range(args.steps + 1):
            plans = []
            for rows, entries, vector, total in zip(seq, mappings, plans_in, accumulated):
                for action, (indices, histories) in enumerate(entries):
                    vector[indices] = policy[histories, :, action]
                plan = realization(rows, vector, vector.size)
                total += plan
                plans.append(plan)
            if step % args.report == 0 or step in (1, args.steps):
                values, _, ivey = game.metrics(policy, nash, [])
                averaged = tuple(z / (step + 1) for z in accumulated)
                ai, an = measure(game, seq, averaged, nash)
                writer.writerow([step, values['ivey'], values['nash_loss'], ai, an])
                stream.flush()
                np.savez_compressed(archive / f'league_{step}.npz', x=plans[0], y=plans[1],
                                    ivey0=ivey[0], ivey1=ivey[1], average_x=averaged[0], average_y=averaged[1])
                print(args.mode, step, round(values['ivey'], 3), round(ai, 3), flush=True)
            if step == args.steps:
                break
            if (args.epoch + step) % 5 == 0:
                reference = policy
            tau = .1 / (1 + (args.epoch + step) / 100) ** .3
            q = critic(policy, *tree, game.term, decks)
            policy = mmd_step(policy, q, reference, tree[1], tree[2], .25, tau, -1)


def iterated(args, game, public, nash):
    directory = args.archive / 'joint'
    model = archived_model(directory, args.epoch, NegamixB(len(public.vocabulary)))
    magnet = archived_model(directory, args.epoch // 5 * 5, NegamixB(len(public.vocabulary)))
    rng = np.random.default_rng(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005)
    archive = args.output.with_suffix('')
    archive.mkdir(parents=True, exist_ok=False)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['step', 'before_ivey', 'target_ivey', 'projected_ivey',
                         'before_nash', 'target_nash', 'projected_nash', 'projected_target_kl'])
        for step in range(args.steps):
            epoch = args.epoch + step
            if epoch % 5 == 0:
                magnet = copy.deepcopy(model)
            tau = .1 / (1 + epoch / 100) ** .3
            before, target, _ = frozen_target(game, model, magnet, 'joint', public, tau)
            labels = torch.from_numpy(target[game.ids].astype('f'))
            for _ in range(120):
                indices = rng.choice(len(game.ids), 512, replace=False)
                logits = model(public.subset(indices))[0]
                loss = -(labels[indices] * logits.log_softmax(-1)).sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            projected = evaluate(game, model, 'joint', public)[0]
            direct = score(game, target, nash)
            start = score(game, before, nash)
            metrics, plans, ivey = game.metrics(projected, nash, [])
            kl = rel_entr(target[game.ids], projected[game.ids]).sum(-1).mean()
            writer.writerow([step, start[0], direct[0], metrics['ivey'],
                             start[1], direct[1], metrics['nash_loss'], kl])
            stream.flush()
            torch.save(model.state_dict(), archive / f'epoch_{step + 1}.pt')
            np.savez_compressed(archive / f'league_{step + 1}.npz',
                                x=plans[0], y=plans[1], ivey0=ivey[0], ivey1=ivey[1])
            print(step, round(start[0], 3), round(direct[0], 3), round(metrics['ivey'], 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['scan', 'nash', 'fixed', 'tabular', 'iterated'])
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--nash', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--arms', nargs='+', default=['baseline', 'sparse', 'detached', 'joint', 'oracle'])
    parser.add_argument('--epoch', type=int, default=16)
    parser.add_argument('--steps', type=int, default=2400)
    parser.add_argument('--report', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--initial-weights', type=Path)
    parser.add_argument('--lr', type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = Game(16)
    public = encode_public(game, enriched=True)
    with np.load(args.nash) as data:
        nash = data['x'], data['y']
    {'scan': scan, 'nash': fit, 'fixed': fit, 'tabular': tabular, 'iterated': iterated}[args.mode](args, game, public, nash)


if __name__ == '__main__':
    main()
