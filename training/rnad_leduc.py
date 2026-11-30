"""Exact R-NaD and NeuRD controls for capped Leduc. SPDX-License-Identifier: BSL-1.0."""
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

from neural_only import A, Game, chance
from neural_wide import save_atomic
from negamix_b import NegamixB, encode_public
from tabular_leduc import ranges_for, sequence_arrays, realization, tree_arrays


@njit
def regularized_tree(policy, behavior, anchor_log, children, counts, owner, terminal, deck, alpha):
    """Return BB action values conditional on acting rank, with full shaped continuation."""
    ranges = ranges_for(behavior, children, counts, owner)
    continuation = terminal / 2
    q = np.zeros_like(policy)
    reach = np.zeros((len(owner), 3))
    for h in range(len(owner) - 1, -1, -1):
        seat = owner[h]
        for a in range(counts[h]):
            child = children[h, a]
            if seat == -2:
                continuation[h] += continuation[child]
                continue
            for rank in range(3):
                reward = -alpha * (np.log(max(policy[h, rank, a], 1e-30)) - anchor_log[h, rank, a])
                for other in range(3):
                    x, y = (rank, other) if seat == 0 else (other, rank)
                    shaped = ((1 - 2 * seat) * continuation[child, x, y]
                              + deck[h, x, y] * reward)
                    continuation[h, x, y] += (1 - 2 * seat) * behavior[h, rank, a] * shaped
                    q[h, rank, a] += ranges[h, 1 - seat, other] * shaped
                    if a == 0:
                        reach[h, rank] += ranges[h, 1 - seat, other] * deck[h, x, y]
                if reach[h, rank] > 0:
                    q[h, rank, a] /= reach[h, rank]
        if seat >= 0:
            reach[h] *= ranges[h, seat]
    return q, reach, continuation, ranges


@njit
def regularized_values(policy, behavior, anchor_log, children, counts, owner, terminal, deck, alpha):
    q, reach, continuation, _ = regularized_tree(
        policy, behavior, anchor_log, children, counts, owner, terminal, deck, alpha)
    return q, reach, continuation[0].sum()


def public_targets(game, decks, continuation, ranges):
    ids = game.ids
    products = ranges[ids, 0, :, None] * ranges[ids, 1, None, :]
    weights = decks[ids] * products
    visits = weights.sum(axis=(1, 2))
    joint = weights / visits[:, None, None]
    weighted_value = continuation[ids] * products
    value = weighted_value.sum(axis=(1, 2)) / visits
    mass0, mass1 = weights.sum(axis=2), weights.sum(axis=1)
    cfv0 = np.divide(weighted_value.sum(axis=2), mass0, out=np.zeros_like(mass0), where=mass0 > 0)
    cfv1 = np.divide(-weighted_value.sum(axis=1), mass1, out=np.zeros_like(mass1), where=mass1 > 0)
    seat0 = (np.array(game.owner)[ids] == 0)
    cfv = np.where(seat0[:, None, None], np.stack((cfv0, cfv1), axis=1), np.stack((cfv1, cfv0), axis=1))
    posterior = np.where(seat0[:, None, None], joint, joint.transpose(0, 2, 1))
    return tuple(torch.from_numpy(a.astype(np.float32)) for a in
                 (value * np.where(seat0, 1, -1), cfv, posterior.reshape(-1, 9), visits / visits.sum()))


def log_policy(probabilities):
    return np.log(np.maximum(probabilities, 1e-30))


def policy_for(logits, legal):
    masked = np.where(legal, logits, -np.inf)
    exp = np.exp(masked - masked.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def nerd_direction(logits, advantage, legal, step, bound=2., clip=1e4):
    advantage = np.clip(advantage, -clip, clip)
    proposed = logits + step * advantage
    return np.where(legal & (proposed >= -bound) & (proposed <= bound), advantage, 0.)


def infosets(game):
    """A fixed encoding of own rank, public state and the full ordered betting path."""
    history = [()] * game.N
    for h, children in enumerate(game.ch):
        for action, child in enumerate(children):
            history[child] = history[h]
            if game.owner[h] >= 0:
                history[child] += (action,)
    positions = max(map(len, history))
    sizes = (2, 2, 17, 17, 17, 5, 2, 4)
    features = np.zeros((len(game.ids), 3, sum(sizes) + 3 + positions * A), np.float32)
    legal = np.zeros((len(game.ids), 1, A), bool)
    for row, h in enumerate(game.ids):
        offset = 0
        for value, size in zip((*game.s[h][:-1], game.pub[h] + 1), sizes):
            features[row, :, offset + value] = 1
            offset += size
        features[row, np.arange(3), offset + np.arange(3)] = 1
        offset += 3
        for position, action in enumerate(history[h]):
            features[row, :, offset + position * A + action] = 1
        legal[row, :, :len(game.ch[h])] = True
    return torch.from_numpy(features), legal


class InformationNet(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.transform = nn.Linear(inputs, 256)
        self.hidden = nn.Linear(256, 64)
        self.output = nn.Linear(64, A + 1)

    def forward(self, features):
        x = self.transform(features).clamp(0, 1)
        x = self.hidden(x).clamp(0, 1)
        result = self.output(x)
        return result[..., :A], result[..., A]


def full_behavior(game, rows):
    result = np.zeros((game.N, 3, A))
    result[game.ids] = rows
    return result


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    game = Game(16)
    features, legal = infosets(game)
    tree = tree_arrays(game)
    decks = np.array([chance(board) for board in game.pub])
    integrated = args.architecture == 'negamix-b'
    public = encode_public(game) if integrated else None
    model = NegamixB() if integrated else InformationNet(features.shape[-1])
    observation = public if integrated else features
    target_model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0., .999), eps=1e-8)
    tabular = args.mode == 'tabular'
    logits = np.zeros((len(game.ids), 3, A))
    parameters = int(np.broadcast_to(legal, logits.shape).sum()) if tabular else sum(
        item.numel() for item in model.parameters())
    with np.load(args.nash) as ref:
        nash = ref['x'], ref['y']
    if tabular:
        current = policy_for(logits, legal)
    else:
        with torch.no_grad():
            current = policy_for(model(observation)[0].numpy(), legal)
    previous = reference = log_policy(full_behavior(game, current))
    seq = [sequence_arrays(seat) for seat in game.groups]
    mappings = []
    for seat, groups in enumerate(game.groups):
        histories = np.array([h for _, _, h in groups])
        entries = []
        for action in range(A):
            starts = seq[seat][:, action + 1]
            valid = starts >= 0
            entries.append((starts[valid, None] + np.arange(3), histories[valid]))
        mappings.append(entries)
    sequences = [np.zeros(size) for size in game.seq]
    total = [np.zeros(size) for size in game.seq]
    league = []
    start = 0
    elapsed = 0.
    cfg = {k: v for k, v in vars(args).items() if k not in ('output', 'resume', 'steps', 'report', 'nash', 'nash_target')}
    if args.resume:
        state = torch.load(args.output / 'resume.pt', weights_only=False)
        state['config'].setdefault('bound', 2.)
        state['config'].setdefault('architecture', 'information')
        assert state['config'] == cfg
        start = state['step']
        logits, previous, reference, total, elapsed = (state[k] for k in (
            'logits', 'previous', 'reference', 'total', 'elapsed'))
        model.load_state_dict(state['model'])
        target_model.load_state_dict(state['target_model'])
        optimizer.load_state_dict(state['optimizer'])
        for step in state['reports']:
            with np.load(args.output / f'league_{step}.npz') as past:
                league.extend([(past['x'], past['y']), (past['ivey0'], past['ivey1'])])
        reports = state['reports']
        output = args.output / 'results.csv'
        lines = output.read_text().splitlines()
        output.write_text('\n'.join([lines[0], *[line for line in lines[1:]
                                               if int(line.split(',')[0]) < start]]) + '\n')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(cfg, indent=2))
        reports = []
    clock = time.perf_counter()
    with (args.output / 'results.csv').open('a', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        if not args.resume:
            writer.writerow(['step', 'ivey', 'nash_loss', 'average_ivey', 'average_nash_loss',
                             'seconds', 'hands', 'gradient_updates', 'parameters',
                             'peak_rss_kib', 'league'])
        for step in range(start, args.steps + 1):
            if tabular:
                current = behavior = policy_for(logits, legal)
            else:
                prediction = model(observation)
                raw, value = prediction[:2]
                current = policy_for(raw.detach().numpy().astype(np.float64), legal)
                with torch.no_grad():
                    behavior = policy_for(target_model(observation)[0].numpy().astype(np.float64), legal)
            full = full_behavior(game, current)
            if step % args.interval == 0 and step > 0 and step != start:
                previous, reference = reference, log_policy(full_behavior(game, behavior))
            plans = []
            for rows, sequence, mapping in zip(seq, sequences, mappings):
                for action, (indices, histories) in enumerate(mapping):
                    sequence[indices] = full[histories, :, action]
                plans.append(realization(rows, sequence, sequence.size))
            if step % args.report == 0 or step in (start, args.steps):
                scores, _, ivey = game.metrics(full, nash, league)
                avg = [(prior + plan) / (step + 1) for prior, plan in zip(total, plans)]
                matrix = game.matrix
                average = (game.br(matrix @ avg[1], 0)[0] + game.br(-matrix.T @ avg[0], 1)[0]) * 250
                average_nash = (nash[0] @ (matrix @ avg[1]) - avg[0] @ (matrix @ nash[1])) * 250
                wall = elapsed + time.perf_counter() - clock
                writer.writerow([step, scores['ivey'], scores['nash_loss'], average,
                                 average_nash, wall, 0, 0 if tabular else step, parameters,
                                 resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                 json.dumps(scores['league'])])
                stream.flush()
                print(step, round(scores['ivey'], 4), round(average, 4), flush=True)
                state = dict(step=step, model=model.state_dict(), target_model=target_model.state_dict(),
                             optimizer=optimizer.state_dict(), logits=logits, previous=previous,
                             reference=reference, total=total, elapsed=wall, reports=reports.copy(), config=cfg)
                save_atomic(args.output / 'resume.pt', lambda stream: torch.save(state, stream))
                if not (args.output / f'checkpoint_{step}.pt').exists():
                    save_atomic(args.output / f'checkpoint_{step}.pt', lambda stream: torch.save(state, stream))
                if not (args.output / f'league_{step}.npz').exists():
                    save_atomic(args.output / f'league_{step}.npz', lambda stream: np.savez_compressed(
                        stream, x=plans[0], y=plans[1], ivey0=ivey[0], ivey1=ivey[1]))
                reports.append(step)
                league.extend([plans, ivey])
                if args.nash_target is not None and scores['nash_loss'] <= args.nash_target:
                    break
            if step == args.steps:
                break
            for running, plan in zip(total, plans):
                running += plan
            fraction = min(1., 2 * (step % args.interval) / args.interval)
            anchor = fraction * reference + (1 - fraction) * previous
            q, reach, continuation, ranges = regularized_tree(
                full, full_behavior(game, behavior), anchor, *tree, game.term, decks, args.alpha)
            q = q[game.ids]
            chosen_value = (current * q).sum(axis=-1)
            advantage = q - chosen_value[..., None]
            if tabular:
                logits += args.lr * nerd_direction(logits, advantage, legal, args.lr, args.bound)
            else:
                direction = nerd_direction(raw.detach().numpy(), advantage, legal, args.lr, args.bound)
                weight = reach[game.ids] / reach.sum()
                weight = torch.from_numpy(weight.astype(np.float32))
                direction = torch.from_numpy(direction.astype(np.float32))
                policy_loss = -(weight * (direction * raw).sum(-1)).sum()
                if integrated:
                    public_value, cfvs, posterior, visits = public_targets(game, decks, continuation, ranges)
                    cfv_pred, log_belief = prediction[2:]
                    rank_mass = posterior.reshape(-1, 3, 3)
                    rank_mass = torch.stack((rank_mass.sum(-1), rank_mass.sum(-2)), dim=1)
                    cfv_loss = (.5 * rank_mass * (cfv_pred - cfvs).square()).sum((1, 2))
                    belief_loss = -(posterior * log_belief).sum(-1)
                    loss = policy_loss + (visits * ((value - public_value).square()
                                                    + 2 * cfv_loss + .1 * belief_loss)).sum()
                else:
                    fitted = torch.from_numpy((behavior * q).sum(-1).astype(np.float32))
                    loss = policy_loss + (weight * (value - fitted).square()).sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1e4)
                optimizer.step()
                with torch.no_grad():
                    for old, new in zip(target_model.parameters(), model.parameters()):
                        old.lerp_(new, .001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['tabular', 'neural'])
    parser.add_argument('--nash', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--interval', type=int, default=500)
    parser.add_argument('--report', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--alpha', type=float, default=.2)
    parser.add_argument('--bound', type=float, default=2.)
    parser.add_argument('--architecture', choices=['information', 'negamix-b'], default='information')
    parser.add_argument('--lr', type=float)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--nash-target', type=float)
    args = parser.parse_args()
    if args.nash_target is not None and (not isfinite(args.nash_target) or args.nash_target < 0):
        parser.error('Nash target must be finite and nonnegative')
    if args.lr is None:
        args.lr = .02 if args.mode == 'tabular' else 5e-5
    if min(args.steps, args.interval, args.report, args.lr, args.bound) <= 0 or args.alpha < 0:
        parser.error('positive budget, interval and learning rate are required')
    if args.mode == 'tabular' and args.architecture != 'information':
        parser.error('the integrated architecture requires neural mode')
    run(args)


if __name__ == '__main__':
    main()
