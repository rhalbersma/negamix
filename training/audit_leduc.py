"""Audit the capped Leduc evaluator and baseline model. SPDX-License-Identifier: BSL-1.0."""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import torch

from neural_only import Game, chance, instant_policy
from neural_wide import Net
from tabular_leduc import critic, mmd_step, tree_arrays


def physical_deck_matrix(game):
    matrices = np.zeros((4, 3, 3))
    deals = list(permutations(range(6), 3))
    for a, b, c in deals:
        ranks = a // 2, b // 2
        matrices[0][ranks] += 1 / len(deals)
        matrices[c // 2 + 1][ranks] += 1 / len(deals)
    by_history = {h: starts for groups in game.groups for _, starts, h in groups}
    rows, cols, payoffs = [], [], []

    def walk(h, x, y):
        state = game.s[h]
        if not game.ch[h]:
            kind, (a, b), board, *fold = state
            for own in range(3):
                for opp in range(3):
                    if kind == 'fold':
                        value = min(a, b) if fold[0] == 1 else -min(a, b)
                    else:
                        score0, score1 = (own == board, own), (opp == board, opp)
                        value = a * ((score0 > score1) - (score0 < score1))
                    rows.append(x + own)
                    cols.append(y + opp)
                    payoffs.append(matrices[board + 1, own, opp] * value)
            return
        seat = game.owner[h]
        for i, child in enumerate(game.ch[h]):
            walk(child, by_history[h][i] if seat == 0 else x,
                 by_history[h][i] if seat == 1 else y)

    walk(0, 0, 0)
    matrix = coo_matrix((payoffs, (rows, cols)), shape=game.matrix.shape).tocsr()
    delta = matrix - game.matrix
    assert np.max(np.abs(delta.data), initial=0) < 1e-13
    return matrices


def audit(game, model, nash):
    physical = physical_deck_matrix(game)
    p, ranges, features, mass, mask, joint = game.policy(model)
    error = 0.0
    for x, y in [nash, game.realization(p)]:
        for seat, objective in enumerate([game.matrix @ y, -(game.matrix.T @ x)]):
            lp = linprog(-objective, A_eq=game.E[seat], b_eq=game.b[seat], method='highs',
                         options={'dual_feasibility_tolerance': 1e-10,
                                  'primal_feasibility_tolerance': 1e-10})
            assert lp.success
            value, br = game.br(objective, seat)
            error = max(error, abs(value + lp.fun), abs(br @ objective - value))
    assert error < 1e-8, error
    assert np.max(abs(game.E[0] @ nash[0] - game.b[0])) < 1e-8
    assert np.max(abs(game.E[1] @ nash[1] - game.b[1])) < 1e-8
    assert abs(game.br(game.matrix @ nash[1], 0)[0] + game.br(-game.matrix.T @ nash[0], 1)[0]) < 1e-8

    # Replay a fixed observation tree using the instantaneous policy API. Its
    # interface sees only the current public state and its own range factors.
    independent = np.ones_like(ranges)
    max_policy_error, max_belief_error = 0.0, 0.0
    for h, actions in enumerate(game.ch):
        seat = game.owner[h]
        if seat >= 0:
            card_weights = physical[game.pub[h] + 1] * np.outer(*independent[h])
            card_weights /= card_weights.sum()
            expected = card_weights if seat == 0 else card_weights.T
            max_belief_error = max(max_belief_error, np.max(abs(expected - joint[h])))
            normalized = independent[h] / independent[h].sum(axis=1, keepdims=True)
            predicted, _, _ = instant_policy(model, game.s[h], normalized, len(actions))
            max_policy_error = max(max_policy_error, np.max(abs(predicted - p[h])))
            assert not np.any(predicted[:, len(actions):])
            assert np.all(joint[h][physical[game.pub[h] + 1].T == 0] == 0)
        for action, child in enumerate(actions):
            independent[child] = independent[h]
            if seat >= 0:
                independent[child, seat] *= p[h, :, action]
    assert max_policy_error < 1e-6 and max_belief_error < 1e-12

    children, counts, owner = tree_arrays(game)
    q = critic(p, children, counts, owner, game.term, np.array([chance(b) for b in game.pub]))
    target = mmd_step(p, q, p, counts, owner, .25, .1, -1)
    values, reference = game.targets(p, ranges, mass, mask, .25, .1, p)
    derivative_error = 0.0
    for seat in (0, 1):
        candidates = [h for h in game.ids if owner[h] == seat and counts[h] > 1]
        for h in candidates[::max(1, len(candidates) // 8)]:
            reach = physical[game.pub[h] + 1] * np.outer(*independent[h])
            rank = int(np.argmax(reach.sum(axis=1 - seat)))
            weight = reach.sum(axis=1 - seat)[rank]
            payoff = []
            for action in (0, 1):
                intervention = p.copy()
                intervention[h, rank] = 0
                intervention[h, rank, action] = 1
                x, y = game.realization(intervention)
                payoff.append(x @ (game.matrix @ y))
            expected = (q[h, rank, 0] - q[h, rank, 1]) * (1 - 2 * seat) * 2 * weight
            derivative_error = max(derivative_error, abs(payoff[0] - payoff[1] - expected))
    assert derivative_error < 1e-10
    mmd_error = float(np.max(abs(target - reference)))
    assert mmd_error < 1e-10
    assert np.max(abs((values * mass).sum(axis=(1, 2)))) < 1e-8

    collisions = defaultdict(list)
    for h in game.ids:
        collisions[features[h].tobytes(), mask[h].tobytes()].append(int(h))
    repeats = [items for items in collisions.values() if len(items) > 1]
    incompatible = 0
    for group in repeats:
        seat = game.owner[group[0]]
        rows = {h: (parent, starts) for parent, starts, h in game.groups[seat]}
        for rank in range(3):
            policies = []
            for h in group:
                parent, starts = rows[h]
                reach = nash[seat][parent + rank]
                if reach > 1e-8:
                    policies.append(nash[seat][np.array(starts) + rank] / reach)
            if len(policies) > 1 and np.max(np.ptp(policies, axis=0)) > 1e-6:
                incompatible += 1
    return dict(br_lp_max_error_half_bb=float(error),
                internal_policy_max_error=float(max_policy_error),
                bayes_joint_max_error=float(max_belief_error), mmd_max_error=mmd_error,
                counterfactual_intervention_error_half_bb=float(derivative_error),
                histories=len(game.ids), distinct_inputs=len(collisions),
                exact_collision_groups=len(repeats), conflicting_lp_group_rank_pairs=incompatible,
                root_nash_value_bb=float(nash[0] @ (game.matrix @ nash[1]) / 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--epoch', type=int, default=220)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Net(64)
    model.load_state_dict(torch.load(args.run / f'epoch_{args.epoch}.pt', weights_only=True))
    with np.load(args.run / 'nash_16.npz') as data:
        print(json.dumps(audit(Game(16), model, (data['x'], data['y'])), indent=2))


if __name__ == '__main__':
    main()
