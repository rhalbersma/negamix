"""Offline CFR+ and exact tabular MMD diagnostics. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
from numba import njit

from neural_only import A, Game, chance


def tree_arrays(game):
    children = np.full((game.N, A), -1, dtype=np.int64)
    for h, actions in enumerate(game.ch):
        children[h, :len(actions)] = actions
    return children, np.array([len(c) for c in game.ch]), np.array(game.owner)


def sequence_arrays(groups):
    rows = np.full((len(groups), A + 1), -1, dtype=np.int64)
    for row, (parent, starts, _) in zip(rows, groups):
        row[0] = parent
        row[1:1 + len(starts)] = starts
    return rows


@njit
def realization(rows, policy, size):
    result = np.ones(size)
    for row in rows[::-1]:
        for start in row[1:]:
            if start < 0:
                break
            for r in range(3):
                result[start + r] = result[row[0] + r] * policy[start + r]
    return result


@njit
def uniform(rows, size):
    policy = np.zeros(size)
    for row in rows:
        count = np.sum(row[1:] >= 0)
        for start in row[1:1 + count]:
            policy[start:start + 3] = 1 / count
    return policy


@njit
def cfr_step(rows, policy, regret, values):
    next_policy = policy.copy()
    for row in rows:
        count = np.sum(row[1:] >= 0)
        for rank in range(3):
            own = 0.0
            for start in row[1:1 + count]:
                own += values[start + rank] * policy[start + rank]
            values[row[0] + rank] += own
            total = 0.0
            for start in row[1:1 + count]:
                idx = start + rank
                regret[idx] = max(0.0, regret[idx] + values[idx] - own)
                total += regret[idx]
            for start in row[1:1 + count]:
                idx = start + rank
                next_policy[idx] = regret[idx] / total if total else 1 / count
    return next_policy


@njit
def best_response(rows, values):
    for row in rows:
        count = np.sum(row[1:] >= 0)
        for r in range(3):
            value = -np.inf
            for start in row[1:1 + count]:
                value = max(value, values[start + r])
            values[row[0] + r] += value
    return values[:3].sum()


@njit
def ranges_for(policy, children, counts, owner):
    # Unnormalized products are sufficient: the critic normalizes out their scale.
    ranges = np.zeros((len(owner), 2, 3))
    ranges[0] = 1
    for h in range(len(owner)):
        for a in range(counts[h]):
            child = children[h, a]
            ranges[child] = ranges[h]
            if owner[h] >= 0:
                ranges[child, owner[h]] *= policy[h, :, a]
    return ranges


@njit
def critic(policy, children, counts, owner, term, deck):
    ranges = ranges_for(policy, children, counts, owner)
    payoffs = term.copy()
    q = np.zeros_like(policy)
    for h in range(len(owner) - 1, -1, -1):
        player = owner[h]
        if player == -1:
            continue
        for a in range(counts[h]):
            child = children[h, a]
            if player == -2:
                payoffs[h] += payoffs[child]
                continue
            for r in range(3):
                numerator = 0.0
                denominator = 0.0
                for other in range(3):
                    weight = ranges[h, 1 - player, other]
                    row, col = (r, other) if player == 0 else (other, r)
                    value = payoffs[child, row, col]
                    payoffs[h, row, col] += policy[h, r, a] * value
                    numerator += value * weight
                    denominator += deck[h, row, col] * weight
                if denominator > 0:
                    q[h, r, a] = (1 - 2 * player) * numerator / (2 * denominator)
    return q


@njit
def mmd_step(policy, q, magnet, counts, owner, eta, tau, update_seat):
    result = policy.copy()
    for h in range(len(owner)):
        if owner[h] < 0 or (update_seat >= 0 and owner[h] != update_seat):
            continue
        for rank in range(3):
            for a in range(counts[h]):
                result[h, rank, a] = (
                    np.log(max(policy[h, rank, a], 1e-30))
                    + eta * (q[h, rank, a] + tau * np.log(max(magnet[h, rank, a], 1e-30)))
                ) / (1 + eta * tau)
            z = result[h, rank, :counts[h]]
            z[:] = np.exp(z - z.max())
            z[:] /= z.sum()
    return result


def measure(game, seq, plans, nash):
    x, y = plans
    a = game.matrix
    return ((best_response(seq[0], a @ y) + best_response(seq[1], -a.T @ x)) * 250,
            (nash[0] @ (a @ y) - x @ (a @ nash[1])) * 250)


def run(args):
    game = Game(16)
    seq = [sequence_arrays(g) for g in game.groups]
    sizes = game.seq
    mapping = []
    for rows, groups in zip(seq, game.groups):
        history_ids = np.array([h for _, _, h in groups])
        entries = []
        for action in range(A):
            valid = rows[:, action + 1] >= 0
            indices = rows[valid, action + 1, None] + np.arange(3)
            entries.append((indices, history_ids[valid]))
        mapping.append(entries)
    with np.load(args.nash) as data:
        nash = data['x'], data['y']
    assert abs(measure(game, seq, nash, nash)[0]) < 1e-7
    decks = np.array([chance(p) for p in game.pub])
    children, counts, owner = tree_arrays(game)
    sequences = [uniform(s, n) for s, n in zip(seq, sizes)]
    regrets = [np.zeros(n) for n in sizes]
    behavior = np.zeros((game.N, 3, A))
    for h in game.ids:
        behavior[h, :, :counts[h]] = 1 / counts[h]
    magnet = behavior.copy()
    history = [behavior]
    replay = []
    total = [np.zeros(n) for n in sizes]
    mass = 0
    a = game.matrix
    transpose = a.T.tocsr()
    clock = time.perf_counter()
    league = []
    if args.archive:
        args.archive.mkdir(parents=True, exist_ok=False)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['iteration', 'ivey', 'average_ivey', 'nash_loss', 'average_nash_loss',
                         'seconds', 'hands', 'gradient_updates', 'parameters', 'peak_rss_kib', 'league'])
        for t in range(args.iterations + 1):
            if args.algorithm == 'mmd':
                for sequence, entries in zip(sequences, mapping):
                    for action, (indices, ids) in enumerate(entries):
                        sequence[indices] = behavior[ids, :, action]
            x, y = [realization(s, p, n) for s, p, n in zip(seq, sequences, sizes)]
            weight = (t + 1) if args.algorithm == 'cfr+' else 1
            if t >= args.average_start:
                total[0] += weight * x
                total[1] += weight * y
                mass += weight
            if t % args.report == 0 or t == args.iterations:
                current, nash_loss = measure(game, seq, (x, y), nash)
                average, average_nash = measure(game, seq, tuple(z / mass for z in total), nash) if mass else (np.nan, np.nan)
                historical = [(x @ (a @ away) - home @ (a @ y)) * 250 for home, away in league]
                writer.writerow([t, current, average, nash_loss, average_nash, time.perf_counter() - clock,
                                 0, 0, int(sum(n - 3 for n in sizes)),
                                 resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, json.dumps(historical)])
                if args.archive:
                    _, r0 = game.br(a @ y, 0)
                    _, r1 = game.br(-(transpose @ x), 1)
                    np.savez_compressed(args.archive / f'league_{t}.npz', x=x, y=y, ivey0=r0, ivey1=r1)
                    league.extend([(x, y), (r0, r1)])
                stream.flush()
                print(args.output.name, t, round(current, 4), round(average, 4), flush=True)
            if t == args.iterations:
                break
            if args.algorithm == 'cfr+':
                # Alternating CFR+ with linear averaging of the evaluated profiles.
                sequences[0] = cfr_step(seq[0], sequences[0], regrets[0], a @ y)
                x_next = realization(seq[0], sequences[0], sizes[0])
                sequences[1] = cfr_step(seq[1], sequences[1], regrets[1], -(transpose @ x_next))
            else:
                if args.refresh and t % args.refresh == 0:
                    magnet = behavior
                tau = args.tau / np.sqrt(1 + t / args.anneal) if args.anneal else args.tau
                eta = args.eta
                if args.damping_window:
                    clock = 1 + t / args.damping_window
                    if not args.constant_magnet_weight:
                        tau = args.tau / clock ** .3
                    if not args.constant_step:
                        eta = max(.05 * args.eta, args.eta / clock ** 1.1)
                q = critic(history[0], children, counts, owner, game.term, decks)
                seat = t % 2 if args.alternating else -1
                if args.predictor:
                    prediction = mmd_step(behavior, q, magnet, counts, owner, eta, tau, seat)
                    q = critic(prediction, children, counts, owner, game.term, decks)
                target = mmd_step(behavior, q, magnet, counts, owner, eta, tau, seat)
                if args.replay > 1:
                    ranges = ranges_for(behavior, children, counts, owner)[game.ids]
                    visit = np.einsum('hi,hij,hj->h', ranges[:, 0], decks[game.ids], ranges[:, 1])
                    replay = (replay + [(target[game.ids], visit)])[-args.replay:]
                    visits = sum(weights.sum() for _, weights in replay)
                    coverage = .5 / (len(replay) * len(game.ids))
                    weights = [.5 * visit / visits + coverage for _, visit in replay]
                    target[game.ids] = (sum(p * w[:, None, None] for (p, _), w in zip(replay, weights))
                                        / sum(weights)[:, None, None])
                behavior = target
                history = (history + [behavior])[-(args.lag + 1):]
        np.savez_compressed(args.output.with_suffix('.npz'), x=x, y=y,
                            average_x=total[0] / mass, average_y=total[1] / mass)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('algorithm', choices=['cfr+', 'mmd'])
    parser.add_argument('--nash', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--archive', type=Path, help='Archive evaluated plans and exact best responses')
    parser.add_argument('--iterations', type=int, default=2000)
    parser.add_argument('--report', type=int, default=100)
    parser.add_argument('--eta', type=float, default=.25)
    parser.add_argument('--tau', type=float, default=.1)
    parser.add_argument('--refresh', type=int, default=5, help='0 holds the initial magnet fixed')
    parser.add_argument('--anneal', type=float, default=0)
    parser.add_argument('--alternating', action='store_true')
    parser.add_argument('--lag', type=int, default=0)
    parser.add_argument('--predictor', action='store_true')
    parser.add_argument('--damping-window', type=float, default=0)
    parser.add_argument('--constant-step', action='store_true')
    parser.add_argument('--constant-magnet-weight', action='store_true')
    parser.add_argument('--replay', type=int, default=1)
    parser.add_argument('--average-start', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.average_start <= args.iterations or args.report <= 0 or args.lag < 0:
        parser.error('invalid averaging interval, reporting interval or lag')
    if args.replay < 1 or (args.replay > 1 and (args.alternating or args.lag)):
        parser.error('target replay requires simultaneous, current-policy target updates')
    if args.damping_window and (args.damping_window < 0 or args.refresh or args.anneal
                                or args.algorithm != 'mmd'):
        parser.error('dynamic damping requires MMD with a fixed magnet and no other schedule')
    run(args)


if __name__ == '__main__':
    main()
