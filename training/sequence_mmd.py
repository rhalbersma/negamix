"""Audit exact sequence-form MMD in capped Leduc. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import time
from pathlib import Path

from numba import njit
import numpy as np

from neural_only import A as ACTIONS, Game, chance
from tabular_leduc import (best_response, cfr_step, critic, mmd_step, realization,
                           sequence_arrays, tree_arrays, uniform)


@njit
def soft_reply(rows, objective, log_reference, temperature):
    """Maximize linear payoff minus temperature times dilated KL."""
    values = objective.copy()
    result = np.zeros(len(values))
    for row in rows:
        count = np.sum(row[1:] >= 0)
        for rank in range(3):
            top = -np.inf
            for start in row[1:1 + count]:
                k = start + rank
                result[k] = values[k] / temperature + log_reference[k]
                top = max(top, result[k])
            total = 0.
            for start in row[1:1 + count]:
                k = start + rank
                result[k] = np.exp(result[k] - top)
                total += result[k]
            values[row[0] + rank] += temperature * (top + np.log(total))
            for start in row[1:1 + count]:
                result[start + rank] /= total
    return result, values[:3].sum()


@njit
def behavior_from_plan(rows, plan):
    policy = uniform(rows, len(plan))
    for row in rows:
        for start in row[1:]:
            if start < 0:
                break
            for r in range(3):
                parent = plan[row[0] + r]
                if parent > 0:
                    policy[start + r] = max(0., plan[start + r]) / parent
    return policy


@njit
def policy_tv(rows, p, q):
    total, biggest = 0., 0.
    for row in rows:
        for rank in range(3):
            difference = 0.
            for start in row[1:]:
                if start < 0:
                    break
                difference += abs(p[start + rank] - q[start + rank]) / 2
            biggest = max(biggest, difference)
            total += difference
    return total / (3 * len(rows)), biggest


@njit
def regularizer(plan, policy, log_anchor):
    return np.dot(plan[3:], np.log(np.maximum(policy[3:], 1e-300)) - log_anchor[3:])


def divergence(plan, p, reference):
    return regularizer(plan, p, np.log(np.maximum(reference, 1e-300)))


def proximal(rows, p, gradient, anchor, alpha, eta):
    total = 1 + eta * alpha
    log_reference = (np.log(np.maximum(p, 1e-300)) + eta * alpha * anchor) / total
    return soft_reply(rows, gradient, log_reference, total / eta)[0]


def gap(rows, payoffs, plans, policies, anchor, alpha):
    return sum(soft_reply(s, g, m, alpha)[1] + alpha * regularizer(x, p, m)
               for s, g, x, p, m in zip(rows, payoffs, plans, policies, anchor))


def run(args):
    game = Game(16)
    rows = [sequence_arrays(group) for group in game.groups]
    A = game.matrix / 2
    transpose = A.T.tocsr()
    u = [uniform(s, n) for s, n in zip(rows, game.seq)]
    with np.load(args.nash) as ref:
        nash = [ref['x'], ref['y']]
    assert abs(best_response(rows[0], A @ nash[1])
               + best_response(rows[1], -(transpose @ nash[0]))) < 1e-8

    def realize(p):
        return [realization(s, r, r.size) for s, r in zip(rows, p)]

    def gradients(z):
        return [A @ z[1], -(transpose @ z[0])]

    def exploit(z):
        return sum(best_response(s, g) for s, g in zip(rows, gradients(z))) * 500

    uniform_plans = realize(u)
    if args.start == 'uniform':
        p = u.copy()
    else:
        if args.start == 'joint':
            with np.load(args.joint) as ref:
                prior = [ref['x'], ref['y']]
        else:
            prior = [(1 - args.perturbation) * q + args.perturbation * neutral
                     for q, neutral in zip(nash, uniform_plans)]
        p = [behavior_from_plan(s, z) for s, z in zip(rows, prior)]
    anchor = ([np.zeros_like(v) for v in u] if args.anchor == 'entropy'
              else [np.log(np.maximum(v, 1e-300)) for v in u])
    if args.method == 'legacy':
        decks = np.array([chance(board) for board in game.pub])
        tree = tree_arrays(game)
        mapping = []
        for seat, group in enumerate(game.groups):
            ids = np.array([h for _, _, h in group])
            for a in range(ACTIONS):
                start = rows[seat][:, a + 1]
                valid = start >= 0
                mapping.append((seat, a, ids[valid], start[valid, None] + np.arange(3)))
        legacy_anchor = None
    regrets = [np.zeros(n) for n in game.seq]
    sums = [np.zeros(n) for n in game.seq]
    total = 0.
    row_visits = 0
    tv = largest = 0.
    adaptive_step = args.eta
    middle_sum = [np.zeros(n) for n in game.seq]
    middle_total = 0.
    clock = time.perf_counter()
    step_size = min(args.eta, args.alpha / np.max(np.abs(A.data)) ** 2) if args.certified else args.eta
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['iteration', 'seat_traversals', 'seconds', 'current_ivey', 'average_ivey',
                         'regularized_gap_mbb', 'gap_at_initial_temperature_mbb', 'alpha', 'eta',
                         'mean_policy_tv', 'max_policy_tv', 'checkpoint_interval_max_tv', 'midpoint_average_ivey'])
        interval_tv = 0.
        for step in range(args.iterations + 1):
            plans = realize(p)
            weight = step + 1 if args.method == 'cfr+' else 1
            if step >= args.average_start:
                for accum, plan in zip(sums, plans):
                    accum += weight * plan
                total += weight
            g = gradients(plans)
            alpha = (args.alpha / (1 + step / args.window) ** args.power
                     if args.method in ('anneal', 'eg', 'adaptive-eg', 'alternating', 'legacy') else args.alpha)
            eta = adaptive_step if args.method == 'adaptive-eg' else step_size
            if args.decay_step:
                eta /= (1 + step / args.window) ** .5
            if step % args.report == 0 or step == args.iterations:
                value = exploit(plans)
                avg = exploit([x / total for x in sums]) if total else np.nan
                mid_avg = exploit([x / middle_total for x in middle_sum]) if middle_total else ''
                if args.method in ('cfr+', 'legacy'):
                    regularized = fixed_gap = ''
                else:
                    regularized = 500 * gap(rows, g, plans, p, anchor, alpha) if alpha else value
                    fixed_gap = 500 * gap(rows, g, plans, p, anchor, args.alpha) if args.alpha else value
                writer.writerow([step, row_visits, time.perf_counter() - clock, value, avg,
                                 regularized, fixed_gap, alpha, eta, tv, largest, interval_tv, mid_avg])
                stream.flush()
                print(step, row_visits, round(value, 5), round(avg, 5), regularized, flush=True)
                interval_tv = 0.
            if step == args.iterations:
                break
            old = p
            if args.method == 'cfr+':
                first = cfr_step(rows[0], p[0], regrets[0], g[0])
                x = realization(rows[0], first, first.size)
                other = cfr_step(rows[1], p[1], regrets[1], -(transpose @ x))
                p = [first, other]
                row_visits += 2
            elif args.method == 'adaptive-eg':
                for attempt in range(25):
                    midpoint = [proximal(s, r, v, m, alpha, eta)
                                for s, r, v, m in zip(rows, old, g, anchor)]
                    middle_plan = realize(midpoint)
                    middle_gradient = gradients(middle_plan)
                    candidate = [proximal(s, r, v, m, alpha, eta)
                                 for s, r, v, m in zip(rows, old, middle_gradient, anchor)]
                    next_plan = realize(candidate)
                    mismatch = eta * sum(np.dot(v - u0, z - y) for v, u0, z, y
                                         in zip(middle_gradient, g, next_plan, middle_plan))
                    budget = sum(divergence(y, mp, r) + divergence(z, n, mp)
                                 for y, mp, r, z, n in zip(middle_plan, midpoint, old, next_plan, candidate))
                    row_visits += 4
                    if mismatch <= .9 * max(0., budget) + 1e-14:
                        break
                    eta *= .5
                else:
                    raise RuntimeError('mirror-prox line search did not accept a step')
                p = candidate
                adaptive_step = min(args.max_eta, eta * 1.03)
                if step >= args.average_start:
                    for average, plan in zip(middle_sum, middle_plan):
                        average += eta * plan
                    middle_total += eta
            elif args.method == 'legacy':
                behavior = np.zeros((game.N, 3, ACTIONS))
                for seat, action, ids, indices in mapping:
                    behavior[ids, :, action] = p[seat][indices]
                if step % 5 == 0:
                    legacy_anchor = behavior
                conditional = critic(behavior, *tree, game.term, decks)
                updated = mmd_step(behavior, conditional, legacy_anchor, tree[1], tree[2],
                                   eta, alpha, -1)
                p = [v.copy() for v in old]
                for seat, action, ids, indices in mapping:
                    p[seat][indices] = updated[ids, :, action]
                row_visits += 2
            elif args.method == 'alternating':
                first = proximal(rows[0], p[0], g[0], anchor[0], alpha, eta)
                x = realization(rows[0], first, first.size)
                other = proximal(rows[1], p[1], -(transpose @ x), anchor[1], alpha, eta)
                p = [first, other]
                row_visits += 2
            else:
                trial = [proximal(s, r, v, m, alpha, eta) for s, r, v, m in zip(rows, p, g, anchor)]
                if args.method == 'eg':
                    g = gradients(realize(trial))
                    p = [proximal(s, r, v, m, alpha, eta) for s, r, v, m in zip(rows, old, g, anchor)]
                    row_visits += 2
                else:
                    p = trial
                row_visits += 2
            change = [policy_tv(s, u0, u1) for s, u0, u1 in zip(rows, old, p)]
            tv = (change[0][0] + change[1][0]) / 2.
            largest = max(change[0][1], change[1][1])
            interval_tv = max(interval_tv, largest)
    np.savez_compressed(args.output.with_suffix('.npz'), x=plans[0], y=plans[1],
                        average_x=sums[0] / total, average_y=sums[1] / total,
                        ivey0=game.br(game.matrix @ plans[1], 0)[1],
                        ivey1=game.br(-(game.matrix.T @ plans[0]), 1)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['cfr+', 'fixed', 'anneal', 'eg', 'adaptive-eg', 'alternating', 'legacy'])
    parser.add_argument('--nash', required=True, type=Path)
    parser.add_argument('--joint', type=Path)
    parser.add_argument('--start', choices=['uniform', 'joint', 'near-nash'], default='uniform')
    parser.add_argument('--anchor', choices=['uniform', 'entropy'], default='uniform')
    parser.add_argument('--alpha', type=float, default=.02)
    parser.add_argument('--eta', type=float, default=1.)
    parser.add_argument('--window', type=float, default=100.)
    parser.add_argument('--power', type=float, default=1.)
    parser.add_argument('--decay-step', action='store_true')
    parser.add_argument('--max-eta', type=float, default=200.)
    parser.add_argument('--average-start', type=int, default=0)
    parser.add_argument('--certified', action='store_true')
    parser.add_argument('--perturbation', type=float, default=.001)
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--report', type=int, default=250)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (min(args.eta, args.window, args.report, args.iterations, args.max_eta) <= 0
            or args.alpha < 0 or (args.certified and args.alpha == 0)
            or not 0 <= args.average_start <= args.iterations):
        parser.error('temperature, step size and experiment budgets must be positive')
    if args.start == 'joint' and args.joint is None:
        parser.error('joint initialization requires its realization archive')
    run(args)


if __name__ == '__main__':
    main()
