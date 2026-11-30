"""Two-seat zero-sum recursive self-play. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import svd

from strategic_perturbations import perturb


@dataclass(frozen=True)
class History:
    # Each chance edge has a probability. Decision edges are in local action order.
    children: tuple = ()
    probabilities: tuple = ()
    seat: int = -1
    information: object = None
    payoff: float = 0.0


def compile_tree(root):
    """Compile explicit histories and check that every infoset has one own prefix."""
    nodes, rows, indices = [], [], {}

    def visit(history, prefix, chance_reach):
        node = len(nodes)
        nodes.append(None)
        row = -1
        if history.seat >= 0:
            key = history.seat, history.information
            entry = (history.seat, *prefix[history.seat], len(history.children))
            row = indices.setdefault(key, len(rows))
            if row == len(rows):
                rows.append(entry)
            elif rows[row] != entry:
                raise ValueError(f"Inconsistent perfect recall or actions at {key}")
        probabilities = history.probabilities
        if history.children and row < 0:
            if len(probabilities) != len(history.children) or not np.isclose(sum(probabilities), 1):
                raise ValueError("Invalid chance probabilities")
            if min(probabilities) < 0:
                raise ValueError("Negative chance probability")
        children = []
        for action, child in enumerate(history.children):
            next_prefix = list(prefix)
            if row >= 0:
                next_prefix[history.seat] = row, action
            probability = probabilities[action] if probabilities else 1.
            children.append(visit(child, next_prefix, chance_reach * probability))
        nodes[node] = (row, children, chance_reach, history.payoff)
        return node

    visit(root, [(-1, -1), (-1, -1)], 1.)
    width = max(len(n[1]) for n in nodes)
    edges = np.full((len(nodes), width), -1, dtype=np.int64)
    information, chance, payoff = [], [], []
    for node, (row, children, reach, value) in enumerate(nodes):
        edges[node, :len(children)] = children
        information.append(row)
        chance.append(reach)
        payoff.append(value)
    return (edges, np.array(information), np.array(chance), np.array(payoff),
            np.array(rows, dtype=np.int64))


@njit
def policy_readout(target, rows):
    policy = np.zeros_like(target)
    for row in range(len(rows)):
        count = rows[row, 3]
        mass = 0.
        for action in range(count):
            policy[row, action] = max(0., target[row, action])
            mass += policy[row, action]
        for action in range(count):
            policy[row, action] = policy[row, action] / mass if mass > 0 else 1. / count
    return policy


@njit
def counterfactual(node, opponent_reach, seat, policy, q, edges, information, chance, payoff, rows):
    row = information[node]
    if edges[node, 0] < 0:
        return chance[node] * payoff[node] * (1 - 2 * seat)
    value = 0.
    for action in range(edges.shape[1]):
        child = edges[node, action]
        if child < 0:
            break
        if row < 0:
            value += counterfactual(child, opponent_reach, seat, policy, q,
                                    edges, information, chance, payoff, rows)
        elif rows[row, 0] == seat:
            continuation = counterfactual(child, opponent_reach, seat, policy, q,
                                         edges, information, chance, payoff, rows)
            q[row, action] += opponent_reach * continuation
            value += policy[row, action] * continuation
        else:
            probability = policy[row, action]
            if probability > 0.:
                continuation = counterfactual(child, opponent_reach * probability, seat, policy, q,
                                             edges, information, chance, payoff, rows)
                value += probability * continuation
    return value


@njit
def response_leaves(node, reach, seat, parent, previous, policy, q,
                    edges, information, chance, payoff, rows):
    row = information[node]
    if edges[node, 0] < 0:
        value = reach * chance[node] * payoff[node] * (1 - 2 * seat)
        if parent >= 0:
            q[parent, previous] += value
            return 0.
        return value
    value = 0.
    for action in range(edges.shape[1]):
        child = edges[node, action]
        if child < 0:
            break
        if row >= 0 and rows[row, 0] == seat:
            value += response_leaves(child, reach, seat, row, action, policy, q,
                                     edges, information, chance, payoff, rows)
        else:
            next_reach = reach if row < 0 else reach * policy[row, action]
            if next_reach > 0.:
                value += response_leaves(child, next_reach, seat, parent, previous, policy, q,
                                         edges, information, chance, payoff, rows)
    return value


@njit
def best_response(policy, seat, tree):
    edges, information, chance, payoff, rows = tree
    q = np.zeros_like(policy)
    total = response_leaves(0, 1., seat, -1, -1, policy, q,
                            edges, information, chance, payoff, rows)
    for row in range(len(rows) - 1, -1, -1):
        owner, parent, action, count = rows[row]
        if owner == seat:
            value = np.max(q[row, :count])
            if parent >= 0:
                q[parent, action] += value
            else:
                total += value
    return total


@njit
def exploitability(policy, tree):
    return max(0., .5 * (best_response(policy, 0, tree) + best_response(policy, 1, tree)))


@njit
def update_regret(regrets, policy, q, rows, seat, iteration, discount):
    for row in range(len(rows)):
        owner, _, _, count = rows[row]
        if owner != seat:
            continue
        baseline = 0.
        for action in range(count):
            baseline += policy[row, action] * q[row, action]
        for action in range(count):
            old = regrets[row, action]
            if discount:
                power = iteration ** (1.5 if old > 0 else 0.5)
                old *= power / (power + 1.)
            value = old + (q[row, action] - baseline)
            regrets[row, action] = value if discount else max(0., value)


@njit
def realization(policy, rows):
    result = np.zeros_like(policy)
    for row in range(len(rows)):
        _, parent, previous, count = rows[row]
        reach = 1. if parent < 0 else result[parent, previous]
        for action in range(count):
            result[row, action] = reach * policy[row, action]
    return result


def feature_projection(rows, seed):
    """A fixed shared tanh layer on one-hot infoset inputs plus a bias column."""
    width = (4 * rows + 2) // 3
    random = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    features = np.ascontiguousarray(np.column_stack(
        (np.tanh(random.standard_normal((rows, width))), np.ones(rows))))
    left, singular, right = svd(features, full_matrices=False)
    rank = np.count_nonzero(singular > np.finfo(float).eps * max(features.shape) * singular[0])
    if rank != rows:
        raise ValueError(f"Expected {rows} independent feature rows, got {rank}")
    inverse = np.ascontiguousarray((right.T / singular) @ left.T)
    return features, inverse, dict(width=width, rank=int(rank),
                                   condition_number=float(singular[0] / singular[-1]))


@njit
def clean(raw, rows, tolerance):
    for row in range(len(rows)):
        for action in range(raw.shape[1]):
            if action >= rows[row, 3] or abs(raw[row, action]) <= tolerance:
                raw[row, action] = 0.
    return raw


@njit
def project(target, features, inverse, residual):
    weights = inverse @ target
    error = features @ weights - target
    residual[0] = max(residual[0], np.max(np.abs(error)))
    residual[1] += np.sum(error ** 2)
    residual[2] += error.size
    zeros = target == 0.
    residual[3] += np.sum(zeros & (error > 0.))
    residual[4] += np.sum((target < 0.) & (target + error >= 0.))
    return weights


@njit
def recover(weights, features, rows):
    raw = features @ weights
    # Snap roundoff near mathematical zero using the readout's global scale.
    return clean(raw, rows, 64. * np.finfo(np.float64).eps * np.max(np.abs(raw)))


@njit
def advance(memory, average, tree, features, inverse, neural, discount,
            averaging_power, start, end, residual, mode=0, amplitude=0., noise_seed=0):
    edges, information, chance, payoff, rows = tree
    for t in range(start + 1, end + 1):
        if mode:
            np.random.seed((noise_seed + t) % (2 ** 32))
        regrets = recover(memory, features, rows) if neural else memory
        policy = policy_readout(regrets, rows)
        total = recover(average, features, rows) if neural else average
        prior = t - 1
        if averaging_power == 1:
            mass = prior * (prior + 1.) / 2.
        elif averaging_power == 2:
            mass = prior * (prior + 1.) * (2. * prior + 1.) / 6.
        else:
            mass = float(prior)
        weight = t ** averaging_power / (mass + t ** averaging_power)
        total = (1. - weight) * total + weight * realization(policy, rows)
        if mode == 7:
            perturb(total, rows, -1, mode, amplitude)
        average = project(total, features, inverse, residual) if neural else total
        for seat in range(2):
            q = np.zeros_like(regrets)
            counterfactual(0, 1., seat, policy, q, edges, information, chance, payoff, rows)
            update_regret(regrets, policy, q, rows, seat, t, discount)
            if 0 < mode < 7:
                perturb(regrets, rows, seat, mode, amplitude)
            memory = project(regrets, features, inverse, residual) if neural else regrets
            if seat == 0:
                regrets = recover(memory, features, rows) if neural else memory
                policy = policy_readout(regrets, rows)
    return memory, average


@njit
def direct_policy(weights, features, rows):
    """Read either neural head as a legal behavioral policy without traversal."""
    return policy_readout(recover(weights, features, rows), rows)
