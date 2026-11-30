"""Matched search-free Leduc self-play controls. SPDX-License-Identifier: BSL-1.0."""
import argparse
import copy
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import torch
from torch.nn import functional as F

from negamix_b import NegamixB, encode_public
from neural_only import Game, SCALE, chance
from neural_wide import Net, belief_ce, labels, save_atomic, save_results
from tabular_leduc import tree_arrays


@njit
def multinomial(n, probabilities, rng):
    counts = np.zeros(len(probabilities), np.int64)
    remaining = probabilities.sum()
    for i in range(len(probabilities) - 1):
        if n == 0 or remaining <= 0:
            break
        p = min(1., max(0., probabilities[i] / remaining))
        counts[i] = rng.binomial(n, p)
        n -= counts[i]
        remaining -= probabilities[i]
    counts[-1] = n
    return counts


@njit
def sample_deals(policy, children, sizes, owner, card_weights, hands, rng):
    """Route sampled rank pairs through actions and physical public-card draws."""
    deals = np.zeros((len(owner), 3, 3), np.int64)
    deals[0] = multinomial(hands, card_weights[0].flatten(), rng).reshape(3, 3)
    for h in range(len(owner)):
        seat = owner[h]
        if seat == -1:
            continue
        count = sizes[h]
        kids = children[h, :count]
        for x in range(3):
            for y in range(3):
                n = deals[h, x, y]
                if n == 0:
                    continue
                if seat == -2:
                    probabilities = card_weights[kids, x, y].copy()
                else:
                    probabilities = policy[h, x if seat == 0 else y, :count].copy()
                probabilities /= probabilities.sum()
                draws = multinomial(n, probabilities, rng)
                for a in range(count):
                    deals[kids[a], x, y] += draws[a]
    return deals


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    game = Game(16)
    ids = game.ids
    tree = tree_arrays(game)
    decks = np.array([chance(board) for board in game.pub])
    public = encode_public(game, enriched=True)
    row_for_history = np.full(game.N, -1)
    row_for_history[ids] = np.arange(len(ids))
    baseline = args.arm == 'baseline'
    model = Net(64) if baseline else NegamixB(len(public.vocabulary))
    magnet_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    with np.load(args.nash) as data:
        nash = data['x'], data['y']
    assert abs(game.br(game.matrix @ nash[1], 0)[0] + game.br(-game.matrix.T @ nash[0], 1)[0]) < 1e-7
    schedule = {key: value for key, value in vars(args).items()
                if key not in ('output', 'nash', 'resume', 'epochs')}
    cfg = dict(**schedule, parameters=sum(p.numel() for p in model.parameters()),
               features=83 if baseline else len(public.vocabulary))
    start, records, league, buffer = 0, [], [], []
    if args.resume:
        saved = torch.load(args.output / 'resume.pt', weights_only=False)
        saved['config'].setdefault('lr_freeze_epoch', None)
        saved['config'].setdefault('tau_freeze_epoch', None)
        if cfg != saved['config']:
            raise ValueError('resume configuration differs')
        start, buffer = saved['epoch'], saved['buffer']
        rng.bit_generator.state = saved['rng']
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        magnet_model.load_state_dict(saved['magnet'])
        records = json.loads((args.output / 'results.json').read_text())[:start] if start else []
        for epoch in range(start):
            with np.load(args.output / f'league_{epoch}.npz') as past:
                league.extend([(past['x'], past['y']), (past['ivey0'], past['ivey1'])])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(cfg, indent=2))

    def forward(histories, features, mass, legal, joint):
        observation = public.subset(row_for_history[histories])
        logits, value, cfv, _ = model(observation, args.arm, joint.reshape(-1, 9))
        return value, cfv, logits

    for epoch in range(start, args.epochs + 1):
        save_atomic(args.output / 'resume.pt', lambda f: torch.save({
            'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'magnet': magnet_model.state_dict(), 'rng': rng.bit_generator.state,
            'buffer': buffer, 'config': cfg}, f))
        begin = time.perf_counter()
        p, ranges, features, mass, legal, joint = game.policy(
            model, None if baseline else forward, condition_on_joint=not baseline)
        scores, plans, ivey = game.metrics(p, nash, league)
        ff, mm, ma, jt = (torch.from_numpy(x[ids].astype(dtype))
                          for x, dtype in ((features, 'f'), (mass, 'f'), (legal, bool), (joint, 'f')))
        log_kl = None
        with torch.no_grad():
            if baseline:
                from neural_wide import belief_metrics

                exact_reach = np.sum(decks[ids] * ranges[ids, 0, :, None] * ranges[ids, 1, None, :], axis=(1, 2))
                log_kl = belief_metrics(model, ff, torch.from_numpy(labels(joint[ids], p[ids])),
                                        exact_reach)['belief_kl']
            elif args.arm != 'sparse':
                _, _, _, log_posterior = model(public, args.arm, jt.flatten(1))
                probs = jt.flatten(1)
                kl = (probs * (probs.clamp_min(1e-30).log() - log_posterior)).sum(-1).numpy()
                exact_reach = np.sum(decks[ids] * ranges[ids, 0, :, None] * ranges[ids, 1, None, :], axis=(1, 2))
                log_kl = float(exact_reach @ kl / exact_reach.sum())
            latency_start = time.perf_counter()
            if baseline:
                for _ in range(100):
                    model(ff[:1], mm[:1], ma[:1])
            else:
                first = public.subset([0])
                for _ in range(100):
                    model(first, args.arm, jt[:1].flatten(1))
            latency = (time.perf_counter() - latency_start) * 1e4
        row = dict(epoch=epoch, hands=epoch * args.hands, gradient_updates=epoch * args.updates,
                   **scores, belief_kl=log_kl, forward_microseconds=latency,
                   evaluation_seconds=time.perf_counter() - begin)
        records.append(row)
        league.extend([plans, ivey])
        for path, write in [(args.output / f'epoch_{epoch}.pt', lambda f: torch.save(model.state_dict(), f)),
                            (args.output / f'league_{epoch}.npz', lambda f: np.savez_compressed(
                                f, x=plans[0], y=plans[1], ivey0=ivey[0], ivey1=ivey[1]))]:
            if not path.exists():
                save_atomic(path, write)
        save_results(args.output / 'results.json', records)
        print(args.arm, epoch, round(row['ivey'], 3), round(row['nash_loss'], 3), log_kl, flush=True)
        if epoch == args.epochs or row['ivey'] < 1:
            break

        begin = time.perf_counter()
        if epoch % 5 == 0:
            magnet_model.load_state_dict(model.state_dict())
        with torch.no_grad():
            magnet_logits = (magnet_model(ff, mm, ma)[2] if baseline
                             else magnet_model(public, args.arm, jt.flatten(1))[0])
        magnet = p.copy()
        magnet[ids] = magnet_logits.softmax(-1).numpy()
        lr_epoch = epoch if args.lr_freeze_epoch is None else min(epoch, args.lr_freeze_epoch)
        tau_epoch = epoch if args.tau_freeze_epoch is None else min(epoch, args.tau_freeze_epoch)
        lr = max(.05 * args.lr, args.lr / (1 + lr_epoch / args.anneal_window) ** 1.1)
        tau = args.tau / (1 + tau_epoch / args.anneal_window) ** .3
        optimizer.param_groups[0]['lr'] = lr
        values, target = game.targets(p, ranges, mass, legal, .25, tau, magnet)
        deals = sample_deals(p, *tree, decks, args.hands, rng)
        assert deals[np.asarray(game.owner) == -1].sum() == args.hands
        sampled = deals[ids]
        counts = sampled.sum(axis=(1, 2))
        sampled = np.where((np.asarray(game.owner)[ids] == 0)[:, None, None],
                           sampled, sampled.transpose(0, 2, 1))
        empirical = np.divide(sampled, counts[:, None, None], out=np.zeros_like(sampled, dtype='f'),
                              where=counts[:, None, None] > 0)
        supervision = (torch.from_numpy(labels(empirical, p[ids])) if baseline
                       else torch.from_numpy(empirical.reshape(-1, 9)))
        buffer = (buffer + [(ff, mm, ma, jt, torch.from_numpy(values[ids].astype('f')),
                             torch.from_numpy(target[ids].astype('f')), supervision, counts)])[-5:]
        stored_counts = np.concatenate([batch[-1] for batch in buffer])
        weights = .5 * stored_counts / stored_counts.sum() + .5 / len(stored_counts)
        metrics = np.zeros(4)
        for update in range(args.updates):
            sampled_ids = rng.choice(len(weights), args.batch_size, p=weights)
            generations, histories = np.divmod(sampled_ids, len(ids))
            packed = [torch.cat([batch[k][histories[generations == i]]
                                 for i, batch in enumerate(buffer)]) for k in range(7)]
            obs, marginals, mask, posterior, cfv_ref, policy_ref, actual = packed
            if baseline:
                val, cfv, logits = model(obs, marginals, mask)
                belief_loss = belief_ce(model.belief_logits(obs), actual)
            else:
                indices = np.concatenate([histories[generations == i] for i in range(len(buffer))])
                logits, val, cfv, log_post = model(public.subset(indices), args.arm, posterior.flatten(1))
                cfv = cfv - (cfv * marginals).sum((1, 2))[:, None, None] / 2
                observed = actual.sum(-1) > 0
                belief_loss = -(actual * log_post).sum() / observed.sum().clamp_min(1)
                if args.arm == 'sparse':
                    belief_loss = belief_loss * 0
            cfv_ref /= SCALE
            losses = torch.stack((F.mse_loss(val, (cfv_ref[:, 0] * marginals[:, 0]).sum(-1)),
                                  2 * F.mse_loss(cfv, cfv_ref),
                                  -.12 * (policy_ref * logits.log_softmax(-1)).sum(-1).mean(),
                                  .1 * belief_loss))
            if update == 0:
                for k, loss in enumerate(losses):
                    gradients = torch.autograd.grad(loss, tuple(model.parameters()),
                                                    retain_graph=True, allow_unused=True)
                    metrics[k] = sum(g.square().sum().item() for g in gradients if g is not None) ** .5
            optimizer.zero_grad()
            losses.sum().backward()
            optimizer.step()
        row.update(train_seconds=time.perf_counter() - begin, lr=lr, tau=tau,
                   weighted_gradient_norm=dict(zip(('value', 'cfv', 'policy', 'belief'), metrics.tolist())))
        save_results(args.output / 'results.json', records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=['baseline', 'sparse', 'detached', 'joint', 'oracle'])
    parser.add_argument('--nash', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hands', type=int, default=100000)
    parser.add_argument('--updates', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=.0005)
    parser.add_argument('--tau', type=float, default=.1)
    parser.add_argument('--anneal-window', type=float, default=100)
    parser.add_argument('--lr-freeze-epoch', type=int)
    parser.add_argument('--tau-freeze-epoch', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.hands, args.updates, args.batch_size, args.lr, args.anneal_window) <= 0 or args.epochs < 0:
        parser.error('invalid training budget or schedule')
    run(args)


if __name__ == '__main__':
    main()
