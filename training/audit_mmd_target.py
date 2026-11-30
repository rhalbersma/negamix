"""Separate MMD target quality, fitting and belief feedback. SPDX-License-Identifier: BSL-1.0."""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from neural_only import Game, SCALE
from neural_wide import Net, belief_ce, labels


def fit_batch(model, optimizer, batch, multitask, belief_weight):
    features, mass, values, target, legal, beliefs = batch
    value, cfv, logits = model(features, mass, legal)
    log_likelihood = (target * logits.log_softmax(-1)).sum(-1).mean()
    loss = -.12 * log_likelihood
    if multitask:
        loss = (F.mse_loss(value, (values[:, 0] * mass[:, 0]).sum(1) / SCALE)
                + 2 * F.mse_loss(cfv, values / SCALE) - .12 * log_likelihood
                + belief_weight * belief_ce(model.belief_logits(features), beliefs))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def divergence(target, policy, weights):
    kl = np.sum(target * (np.log(np.maximum(target, 1e-30))
                          - np.log(np.maximum(policy, 1e-30))), axis=-1).mean(axis=1)
    return np.mean(kl), weights @ kl


@torch.no_grad()
def frozen_policy(model, policy, ids, inputs):
    features, mass, _, _, legal, _ = inputs
    _, _, logits = model(features, mass, legal)
    probs = logits.softmax(-1).numpy().astype(np.float64)
    probs = .99999 * probs + .00001 * legal[:, None, :].numpy() / legal.sum(1).numpy()[:, None, None]
    frozen = policy.copy()
    frozen[ids] = probs / probs.sum(-1, keepdims=True)
    return frozen


def run(args):
    torch.set_num_threads(2)
    game = Game(16)
    ids = game.ids
    with np.load(args.run / 'nash_16.npz') as ref:
        nash = ref['x'], ref['y']
    saved = torch.load(args.run / 'resume.pt', weights_only=False)
    config = saved['config']
    arms = [('fresh_policy', False, False), ('fresh_multitask', False, True),
            ('fresh_head', False, False)]
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        if args.magnet_scan:
            writer.writerow(['epoch', 'magnet', 'tau', 'starting_ivey', 'target_ivey', 'target_nash_loss'])
        elif args.target_scan:
            writer.writerow(['epoch', 'starting_ivey', 'target_ivey', 'target_vs_starting_ivey',
                             'starting_nash_loss', 'target_nash_loss'])
        else:
            writer.writerow(['epoch', 'arm', 'steps', 'blend', 'ivey', 'nash_loss',
                             'uniform_target_kl', 'weighted_target_kl'])
        for epoch in args.epochs:
            model = Net(config['width'])
            model.load_state_dict(torch.load(args.run / f'epoch_{epoch}.pt', weights_only=True))
            magnet_model = Net(config['width'])
            magnet_model.load_state_dict(torch.load(
                args.run / f'epoch_{epoch // 5 * 5}.pt', weights_only=True))
            policy, ranges, features, mass, legal, joint = game.policy(model)
            f = torch.from_numpy(features[ids])
            m = torch.from_numpy(mass[ids].astype('f'))
            legal_tensor = torch.from_numpy(legal[ids])
            with torch.no_grad():
                _, _, logits = magnet_model(f, m, legal_tensor)
            magnet = policy.copy()
            magnet[ids] = logits.softmax(-1).numpy()
            if args.magnet_scan:
                baseline, _, _ = game.metrics(policy, nash, [])
                with torch.no_grad():
                    _, _, logits = model(f, m, legal_tensor)
                refreshed = magnet.copy()
                refreshed[ids] = logits.softmax(-1).numpy()
                for name, anchor, tau in [('scheduled', magnet, .1), ('fresh', refreshed, .1),
                                          ('scheduled', magnet, .025), ('disabled', magnet, 0)]:
                    _, target = game.targets(policy, ranges, mass, legal, config['eta'], tau, anchor)
                    scores, _, _ = game.metrics(target, nash, [])
                    writer.writerow([epoch, name, tau, baseline['ivey'], scores['ivey'], scores['nash_loss']])
                stream.flush()
                continue
            values, target = game.targets(policy, ranges, mass, legal, config['eta'],
                                          config['tau'], magnet)
            if args.target_scan:
                starting, _, starting_ivey = game.metrics(policy, nash, [])
                scores, _, _ = game.metrics(target, nash, [starting_ivey])
                writer.writerow([epoch, starting['ivey'], scores['ivey'], -scores['league'][0],
                                 starting['nash_loss'], scores['nash_loss']])
                stream.flush()
                continue
            rng = np.random.default_rng(config['seed'] + epoch)
            if epoch == saved['epoch']:
                rng.bit_generator.state = saved['rng']
            counts = game.sample_counts(ranges, policy, config['hands'], rng)[ids].astype(float)
            minibatch_rng = copy.deepcopy(rng.bit_generator.state)
            coverage = config['coverage']
            weights = (1 - coverage) * counts / counts.sum() + coverage / len(counts)
            inputs = (f, m, torch.from_numpy(values[ids].astype('f')),
                      torch.from_numpy(target[ids].astype('f')), legal_tensor,
                      torch.from_numpy(labels(joint[ids], policy[ids])))

            def record(name, steps, behavior, blend=''):
                scores, _, _ = game.metrics(behavior, nash, [])
                writer.writerow([epoch, name, steps, blend, scores['ivey'], scores['nash_loss'],
                                 *divergence(target[ids], behavior[ids], weights)])
                stream.flush()
                print(epoch, name, steps, blend, round(scores['ivey'], 3), flush=True)

            record('starting_policy', 0, policy)
            record('exact_target', 0, target)
            for blend in (.125, .25, .5):
                record('behavioral_blend', 0, (1 - blend) * policy + blend * target, blend)
            epoch_arms = arms
            if epoch == saved['epoch']:
                epoch_arms = arms + [('replay_policy', True, False), ('replay_multitask', True, True)]
            for name, replay, multitask in epoch_arms:
                branch = copy.deepcopy(model)
                if name == 'fresh_head':
                    branch.requires_grad_(False)
                    branch.out.requires_grad_(True)
                optimizer = torch.optim.AdamW(branch.parameters(), lr=config['lr'])
                generator = np.random.default_rng()
                generator.bit_generator.state = copy.deepcopy(minibatch_rng)
                if replay:
                    entries = [*saved['buffer'][-4:], (inputs, counts)]
                    data = [torch.cat([batch[i] for batch, _ in entries]) for i in range(6)]
                    visits = np.concatenate([visits for _, visits in entries])
                    visits /= visits.sum()
                    sampling = (1 - coverage) * visits + coverage / len(visits)
                else:
                    data, sampling = inputs, weights
                for step in range(1, max(args.steps) + 1):
                    batch = generator.choice(len(sampling), 1024, p=sampling)
                    fit_batch(branch, optimizer, [x[batch] for x in data], multitask, config['weight'])
                    if step in args.steps:
                        record(name + '_frozen', step, frozen_policy(branch, policy, ids, inputs))
                        record(name + '_live', step, game.policy(branch)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Trusted baseline archive')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', nargs='+', type=int, default=[30, 40, 45, 220])
    parser.add_argument('--steps', nargs='+', type=int, default=[120, 480])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--magnet-scan', action='store_true')
    modes.add_argument('--target-scan', action='store_true',
                        help='Evaluate direct targets against fresh and starting best responses')
    args = parser.parse_args()
    if min(args.steps) < 1 or min(args.epochs) < 0:
        parser.error('steps must be positive and epochs nonnegative')
    run(args)


if __name__ == '__main__':
    main()
