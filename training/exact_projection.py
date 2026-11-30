"""Full-tree, replay-free projected self-play. SPDX-License-Identifier: BSL-1.0."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from negamix_b import NegamixB, encode_public
from neural_only import Game, SCALE, chance
from neural_wide import save_atomic, save_results
from probe_mmd_projection import evaluate
from rnad_leduc import nerd_direction
from tabular_leduc import critic, ranges_for, tree_arrays


def counterfactual_weights(game, policy, tree, decks, mode, q):
    ids = game.ids
    if mode == 'uniform':
        return np.full((len(ids), 3), 1 / (3 * len(ids)))
    reaches = ranges_for(policy, *tree)
    weights = np.empty((len(ids), 3))
    for seat in (0, 1):
        selected = np.asarray(game.owner)[ids] == seat
        histories = ids[selected]
        chance_weights = decks[histories]
        if seat == 1:
            chance_weights = chance_weights.transpose(0, 2, 1)
        weights[selected] = (chance_weights @ reaches[histories, 1 - seat, :, None]).squeeze(-1)
    if mode == 'spread':
        for row, h in enumerate(ids):
            spread = np.ptp(q[h, :, :len(game.ch[h])], axis=-1)
            weights[row] *= spread
        if weights.sum() == 0:
            return counterfactual_weights(game, policy, tree, decks, 'reach', q)
    return weights / weights.sum()


def forward_policy(game, model, public):
    return evaluate(game, model, 'joint', public)


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    game = Game(16)
    public = encode_public(game, enriched=True)
    model = NegamixB(len(public.vocabulary), args.residual)
    ids = game.ids
    tree = tree_arrays(game)
    decks = np.array([chance(b) for b in game.pub])
    if args.initial_archive:
        with torch.no_grad():
            model.load_state_dict(torch.load(args.initial_archive / f'epoch_{args.initial_epoch}.pt',
                                             weights_only=True), strict=not args.residual)
    magnet_model = copy.deepcopy(model)
    if args.initial_archive:
        state = torch.load(args.initial_archive / f'epoch_{args.initial_epoch // 5 * 5}.pt',
                           weights_only=True)
        magnet_model.load_state_dict(state, strict=not args.residual)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    with np.load(args.nash) as ref:
        nash = ref['x'], ref['y']
    cfg = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
           if key not in ('output', 'resume', 'iterations')}
    cfg['parameters'] = sum(p.numel() for p in model.parameters())
    records, league, start = [], [], 0
    if args.resume:
        state = torch.load(args.output / 'resume.pt', weights_only=False)
        if cfg != state['config']:
            raise ValueError('resume configuration differs')
        start = state['step']
        model.load_state_dict(state['model'])
        magnet_model.load_state_dict(state['magnet'])
        optimizer.load_state_dict(state['optimizer'])
        records = json.loads((args.output / 'results.json').read_text())[:start]
        for step in range(start):
            with np.load(args.output / f'league_{step}.npz') as z:
                league.extend([(z['x'], z['y']), (z['ivey0'], z['ivey1'])])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(cfg, indent=2))
    start_clock = time.perf_counter()
    for step in range(start, args.iterations):
        begin = time.perf_counter()
        p, reach, _, mass, mask, joint = forward_policy(game, model, public)
        epoch = step + (args.initial_epoch if args.initial_archive else 0)
        if epoch % 5 == 0:
            magnet_model = copy.deepcopy(model)
        with torch.no_grad():
            reference = p.copy()
            reference[ids] = magnet_model(public)[0].softmax(-1).numpy()
        tau = .1 / (1 + epoch / 100) ** .3
        cfv, target = game.targets(p, reach, mass, mask, .25, tau, reference)
        q = critic(p, *tree, game.term, decks)
        before, _, _ = game.metrics(p, nash, [])
        direct, _, _ = game.metrics(target, nash, [])
        weight = torch.from_numpy(counterfactual_weights(game, p, tree, decks, args.weighting, q).astype('f'))
        label = torch.from_numpy(target[ids].astype('f'))
        empirical = torch.from_numpy(joint[ids].astype('f')).flatten(1)
        marginal = torch.from_numpy(mass[ids].astype('f'))
        cfv_target = torch.from_numpy(cfv[ids].astype('f')) / SCALE
        raw_reach = ranges_for(p, *tree)
        visits = (decks[ids] * raw_reach[ids, 0, :, None] * raw_reach[ids, 1, None, :]).sum((1, 2))
        visits = torch.from_numpy((visits / visits.sum()).astype('f'))
        advantage = q[ids] - (p[ids] * q[ids]).sum(-1, keepdims=True)
        legal = mask[ids, None, :]
        entropy = (label * label.clamp_min(1e-30).log()).sum(-1)
        updates = 0
        while True:
            logits, value, cfv_prediction, log_belief = model(public)
            log_policy = logits.log_softmax(-1)
            kl = entropy - (label * log_policy).sum(-1)
            weighted_kl = (weight * kl).sum()
            uniform_kl = kl.mean()
            if updates == args.max_updates or (not args.direct and max(weighted_kl.item(), uniform_kl.item()) <= args.kl):
                break
            policy_loss = weighted_kl
            if args.direct:
                directions = nerd_direction(logits.detach().numpy(), advantage, legal, args.lr, bound=8)
                policy_loss = -(weight * (torch.from_numpy(directions.astype('f')) * logits).sum(-1)).sum()
            loss = policy_loss
            if args.joint_losses:
                v = (cfv_target[:, 0] * marginal[:, 0]).sum(-1)
                cfv_prediction = cfv_prediction - (cfv_prediction * marginal).sum((1, 2))[:, None, None] / 2
                loss = (loss + (visits * (value - v).square()).sum()
                        + 2 * F.mse_loss(cfv_prediction, cfv_target)
                        - .1 * (visits * (empirical * log_belief).sum(-1)).sum())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            updates += 1
        projected, _, _, _, _, posterior = forward_policy(game, model, public)
        actual, plans, ivey = game.metrics(projected, nash, league)
        prediction = log_belief.detach()
        expected = torch.from_numpy(posterior[ids].astype('f')).flatten(1)
        belief_kl = (expected * (expected.clamp_min(1e-30).log() - prediction)).sum(-1)
        fit_s = time.perf_counter() - begin
        row = dict(step=step, before=before['ivey'], target=direct['ivey'], projected=actual['ivey'],
                   strategic_delta=direct['ivey'] - before['ivey'],
                   projection_delta=actual['ivey'] - direct['ivey'],
                   projected_nash=actual['nash_loss'], weighted_kl=float(weighted_kl.detach()),
                   uniform_kl=float(uniform_kl.detach()), belief_kl=float(belief_kl.mean()), inner_updates=updates,
                   elapsed_seconds=fit_s, invocation_seconds=time.perf_counter() - start_clock,
                   historical_league=actual['league'])
        records.append(row)
        league.extend([plans, ivey])
        print(step, row['before'], row['target'], row['projected'], row['uniform_kl'], updates, flush=True)
        save_atomic(args.output / f'epoch_{step}.pt', lambda f: torch.save(model.state_dict(), f))
        save_atomic(args.output / f'league_{step}.npz', lambda f: np.savez_compressed(
            f, x=plans[0], y=plans[1], ivey0=ivey[0], ivey1=ivey[1]))
        save_results(args.output / 'results.json', records)
        save_atomic(args.output / 'resume.pt', lambda f: torch.save(
            dict(step=step + 1, model=model.state_dict(), magnet=magnet_model.state_dict(),
                 optimizer=optimizer.state_dict(), config=cfg), f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--nash', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--initial-archive', type=Path)
    ap.add_argument('--initial-epoch', type=int, default=16)
    ap.add_argument('--iterations', type=int, default=8)
    ap.add_argument('--max-updates', type=int, default=160)
    ap.add_argument('--kl', type=float, default=1e-5)
    ap.add_argument('--lr', type=float, default=.0005)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--weighting', choices=['uniform', 'reach', 'spread'], default='uniform')
    ap.add_argument('--residual', action='store_true')
    ap.add_argument('--direct', action='store_true')
    ap.add_argument('--joint-losses', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if min(args.iterations, args.max_updates, args.kl, args.lr) <= 0:
        ap.error('positive budgets and tolerances are required')
    run(args)


if __name__ == '__main__':
    main()
