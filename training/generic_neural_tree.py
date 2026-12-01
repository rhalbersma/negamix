"""Game-independent full-depth strategic recursion. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class Node:
    actor: int
    edges: tuple = ()
    payoff: float = 0.
    info: object = None
    observation: int = -1
    channel: int = 0


def compile_tree(root, observations, payoff_units):
    """Compile explicit histories and validate perfect recall and leaf chance."""
    infos, histories = {}, []
    groups, seats, parents, counts = [], [], [], []

    def walk(node, previous, chance):
        h = len(histories)
        histories.append(None)
        index = -1
        if node.actor >= 0:
            owner = node.actor
            key = (owner, node.info)
            # Ordered action IDs in this explicit adapter are their edge slots.
            descriptor = (owner, previous[owner], len(node.edges),
                          node.observation, node.channel)
            if key not in infos:
                infos[key] = (len(infos), descriptor)
                seats.append(owner)
                parents.append(previous[owner])
                counts.append(len(node.edges))
                groups.append((node.observation, node.channel))
            index, observed = infos[key]
            if observed != descriptor:
                raise ValueError(f'imperfect recall or inconsistent actions at {key}')
        elif node.actor == -2:
            if (any(not np.isfinite(prob) or prob <= 0. for prob, _ in node.edges)
                    or abs(sum(prob for prob, _ in node.edges) - 1.) > 1e-14):
                raise ValueError(f'invalid chance distribution at history {h}')
        elif node.actor != -1 or node.edges:
            raise ValueError('invalid terminal or actor')
        edges = []
        for a, (prob, child) in enumerate(node.edges):
            seq = list(previous)
            if index >= 0:
                seq[node.actor] = (index, a)
            edges.append(walk(child, seq, chance * prob if node.actor == -2 else chance))
        histories[h] = (node.actor, index, edges, chance, node.payoff, *previous)
        return h

    walk(root, [(-1, -1), (-1, -1)], 1.)
    n = len(histories)
    width = max(counts)
    children = np.full((n, max(len(record[2]) for record in histories)), -1, dtype=np.int64)
    reps = np.full(len(seats), -1, dtype=np.int64)
    for h, (_, info, edges, _, _, _, _) in enumerate(histories):
        children[h, :len(edges)] = edges
        if info >= 0:
            reps[info] = h
    owners, indices, _, chance, payoff, seq0, seq1 = zip(*histories)
    counts = np.asarray(counts)
    groups = np.asarray(groups)
    if len(set(map(tuple, groups))) != len(groups):
        raise ValueError('each information set needs a distinct observation/channel pair')
    if np.min(groups) < 0 or np.max(groups[:,0]) >= len(observations):
        raise ValueError('invalid observation or private channel')
    return Tree(observations, payoff_units, groups, counts, np.asarray(seats),
                (children, np.asarray(owners), np.asarray(indices), np.asarray(chance),
                 np.asarray(payoff)/payoff_units, np.asarray([seq0,seq1]), reps,
                 np.asarray(parents), counts, np.asarray(seats), width))


@dataclass
class Tree:
    observations: np.ndarray
    payoff_units: float
    groups: np.ndarray
    counts: np.ndarray
    seats: np.ndarray
    data: tuple


@njit
def policy(scores, n_actions):
    p = np.zeros_like(scores)
    for i in range(len(p)):
        n = n_actions[i]
        total = 0.
        for a in range(n):
            p[i,a] = max(0., scores[i,a])
            total += p[i,a]
        if total > 0.:
            p[i,:n] /= total
        else:
            p[i,:n] = 1./n
    return p


@njit
def forward(p, tree):
    children, owners, info, _, _, _, _, _, counts, _, _ = tree
    reach = np.empty((len(owners), 2))
    reach[0] = 1.
    for h in range(len(owners)):
        actor = owners[h]
        i = info[h]
        for a in range(children.shape[1]):
            child = children[h,a]
            if child < 0:
                break
            reach[child,0] = reach[h,0]
            reach[child,1] = reach[h,1]
            if actor >= 0:
                reach[child,actor] *= p[i,a]
    return reach


@njit
def evaluate(p, reach, tree, seat):
    children, owners, info, chance, payoff, _, _, _, counts, _, width = tree
    # Propagate board chance by taking its conditional ratio. All chance is
    # stored in absolute form to pool disjoint histories of an information set.
    value = np.empty(len(owners))
    q = np.zeros((len(counts), width))
    for h in range(len(owners)-1, -1, -1):
        actor = owners[h]
        i = info[h]
        if actor == -1:
            value[h] = payoff[h]
        else:
            total = 0.
            for a in range(children.shape[1]):
                child = children[h,a]
                if child < 0:
                    break
                if actor == -2:
                    total += (chance[child]/chance[h])*value[child]
                else:
                    total += p[i,a]*value[child]
                    if actor == seat:
                        q[i,a] += (1-2*seat)*chance[h]*reach[h,1-seat]*value[child]
            value[h] = total
    return q, value[0]


@njit
def best_responses(p, tree):
    _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(p, tree)
    results = np.zeros(2)
    for seat in range(2):
        weighted = np.zeros((len(counts), width))
        for h in range(len(owners)):
            if owners[h] != -1:
                continue
            i, a = seq[seat,h]
            val = (1-2*seat)*chance[h]*reach[h,1-seat]*payoff[h]
            if i < 0:
                results[seat] += val
            else:
                weighted[i,a] += val
        # The first visit to a perfect-recall information set follows its
        # unique own parent, even if other visits have different tree depths.
        for i in range(len(counts)-1, -1, -1):
            if seats[i] != seat:
                continue
            v = np.max(weighted[i,:counts[i]])
            j, a = parent[i]
            if j < 0:
                results[seat] += v
            else:
                weighted[j,a] += v
    return results


@njit
def realization(p, reach, tree):
    _, _, _, _, _, _, reps, _, _, seats, _ = tree
    result = np.empty_like(p)
    for i in range(len(p)):
        result[i] = p[i] * reach[reps[i], seats[i]]
    return result


@njit
def strategic_step(regret, p, q, counts, seats, seat, discounted, positive, negative):
    for i in range(len(p)):
        if seats[i] != seat:
            continue
        n = counts[i]
        mean = 0.
        for a in range(n):
            mean += p[i,a]*q[i,a]
        for a in range(n):
            updated = regret[i,a] + q[i,a] - mean
            if discounted:
                updated *= positive if updated > 0. else negative
            else:
                updated = max(0., updated)
            regret[i,a] = updated
