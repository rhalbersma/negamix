"""Public-belief search in standard fixed-limit Leduc. SPDX-License-Identifier: BSL-1.0."""

from numba import njit
import numpy as np


def layouts(game, depth):
    """Stop when the next actor has spent their decision quota. Chance is free."""
    roots = []
    kinds = []
    for root in game.ids:
        nodes, codes = [], []

        def visit(h, used):
            actor = game.owner[h]
            nodes.append(h)
            if actor >= 0 and used[actor] == depth:
                codes.append(-3)
                return
            codes.append(actor)
            if actor >= 0:
                used = tuple(n + (seat == actor) for seat, n in enumerate(used))
            for child in game.ch[h]:
                visit(child, used)

        visit(root, (0, 0))
        roots.append(nodes)
        kinds.append(codes)

    length = np.array([len(nodes) for nodes in roots])
    nodes = np.full((len(length), length.max()), -1)
    codes = np.full_like(nodes, -4)
    for i, count in enumerate(length):
        nodes[i, :count] = roots[i]
        codes[i, :count] = kinds[i]
    return nodes, codes, length


@njit
def kernel_pass(policy, children, counts, nodes, kinds, values):
    """Pair-conditioned seat-0 payoff with private-deal and board chance included."""
    for i in range(len(nodes) - 1, -1, -1):
        h, actor = nodes[i], kinds[i]
        if actor in (-1, -3):
            continue
        for r in range(3):
            for s in range(3):
                value = 0.
                for a in range(counts[h]):
                    child = children[h, a]
                    mass = 1.
                    if actor >= 0:
                        mass = policy[h, r if actor == 0 else s, a]
                    value += mass * values[child, r, s]
                values[h, r, s] = value


@njit
def reach_pass(policy, children, counts, nodes, kinds, reach):
    """Track action reach by seat and rank. Board chance lives in the kernel."""
    for i in range(len(nodes)):
        h, actor = nodes[i], kinds[i]
        if actor in (-1, -3):
            continue
        for a in range(counts[h]):
            child = children[h, a]
            for seat in range(2):
                for rank in range(3):
                    mass = 1.
                    if seat == actor:
                        mass = policy[h, rank, a]
                    reach[child, seat, rank] = reach[h, seat, rank] * mass


@njit
def cfv(values, opponent, seat, rank):
    total = 0.
    for r in range(3):
        value = values[rank, r] if seat == 0 else -values[r, rank]
        total += value * opponent[r]
    return total


@njit
def local_solve(blueprint, neutral, warm_mass, budget, children, counts, nodes,
                kinds, root_reach, leaves):
    policy = blueprint.copy()
    regrets = np.zeros_like(blueprint)
    reach = np.empty((len(policy), 2, 3))
    values = leaves.copy()
    root = nodes[0]
    first = kinds[0]
    for i in range(len(nodes)):
        h = nodes[i]
        if kinds[i] >= 0:
            if warm_mass > 0.:
                regrets[h] = warm_mass * policy[h]
            else:
                policy[h] = neutral[h]

    # Positive scaling of either seat's root reach leaves the target game
    # unchanged. Normalize it so the fixed warm-start mass has a common unit.
    fallbacks = 0
    for seat in range(2):
        mass = root_reach[seat].sum()
        if mass > 0.:
            reach[root, seat] = root_reach[seat] / mass
        else:
            reach[root, seat] = 1. / 3.
            fallbacks += 1

    average = np.zeros_like(policy[root])
    passes = 0
    contractions = 0
    for t in range(1, budget + 1):
        for seat in (first, 1 - first):
            if not np.any(kinds == seat):
                continue
            reach_pass(policy, children, counts, nodes, kinds, reach)
            kernel_pass(policy, children, counts, nodes, kinds, values)
            passes += 1
            for i in range(len(nodes)):
                h = nodes[i]
                if kinds[i] != seat:
                    continue
                actions = counts[h]
                opponent = reach[h, 1 - seat]
                contractions += 3 * (actions + 1)
                for rank in range(3):
                    baseline = cfv(values[h], opponent, seat, rank)
                    mass = 0.
                    for a in range(actions):
                        delta = cfv(values[children[h, a]], opponent, seat, rank) - baseline
                        regrets[h, rank, a] = max(0., regrets[h, rank, a] + delta)
                        mass += regrets[h, rank, a]
                    for a in range(actions):
                        policy[h, rank, a] = regrets[h, rank, a] / mass if mass > 0. else 1. / actions
        average += t * policy[root]
    return average / (budget * (budget + 1) / 2.), passes, contractions, fallbacks


@njit
def deploy(blueprint, neutral, warm_mass, budget, children, counts, owners,
           roots, nodes, kinds, lengths, leaves):
    policy = blueprint.copy()
    reach = np.empty((len(policy), 2, 3))
    reach[0] = 1.
    root_index = 0
    passes, visits, contractions, fallbacks = 0, 0, 0, 0
    for h in range(len(policy)):
        actor = owners[h]
        if actor >= 0:
            assert h == roots[root_index]
            n = lengths[root_index]
            policy[h], work, cfvs, nulls = local_solve(
                blueprint, neutral, warm_mass, budget, children, counts,
                nodes[root_index, :n], kinds[root_index, :n], reach[h], leaves)
            passes += work
            visits += 2 * n * work  # forward and backward kernels, including frontier
            contractions += cfvs
            fallbacks += nulls
            root_index += 1
        for a in range(counts[h]):
            child = children[h, a]
            reach[child] = reach[h]
            if actor >= 0:
                reach[child, actor] *= policy[h, :, a]
    return policy, reach, passes, visits, contractions, fallbacks
