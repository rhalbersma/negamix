"""Small public-tree layout for the Leduc reproduction. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from four_quadrant_cfr import materialized, initial
from generic_neural_tree import best_responses


@dataclass(frozen=True)
class PublicTree:
    tree: tuple
    observation: np.ndarray
    hand: np.ndarray
    representative: np.ndarray


class Leduc:
    def __init__(self):
        self.game = game = materialized('leduc')
        children, actors, info, chance = game.data[:4]
        self.nodes = np.array([np.flatnonzero(game.groups[:, 0] == obs) for obs in
                               np.unique(game.groups[:, 0])])
        self.nodes = np.asarray([rows[np.argsort(game.groups[rows, 1])] for rows in self.nodes])
        obs = np.full(len(actors), -1, dtype=np.int64)
        obs[actors >= 0] = game.groups[info[actors >= 0], 0]
        self.roots = [np.flatnonzero(obs == i) for i in range(len(self.nodes))]
        self.public_seats = game.seats[self.nodes[:, 0]]
        self.first = int(obs[self.roots[0][0]])
        self.types = np.zeros((len(actors), 2), dtype=np.int64)

        def ranks(h, known):
            if actors[h] >= 0:
                known = list(known)
                known[actors[h]] = game.groups[info[h], 1]
            for child in children[h]:
                if child >= 0:
                    ranks(child, known)
            self.types[h] = known

        # The private deal is chosen at the first chance node. Recover it from
        # the two first owners below that node, then propagate it throughout.
        for h in children[0]:
            if h < 0:
                break
            first = game.groups[info[h], 1]
            second = next(game.groups[info[c], 1] for c in children[h] if c >= 0 and actors[c] == 1)
            ranks(h, [first, second])
        np.testing.assert_array_equal(self.types[actors >= 0, actors[actors >= 0]],
                                      game.groups[info[actors >= 0], 1])
        self.layout = PublicTree(game.data, obs, self.types, game.data[6])
        self.following, self.descendants = [], []
        self.parent = np.full(len(self.nodes), -1, dtype=np.int64)

        def next_public(h, out):
            if actors[h] >= 0:
                out.add(int(obs[h]))
            elif actors[h] == -2:
                for c in children[h]:
                    if c >= 0:
                        next_public(c, out)

        def history(h, out):
            out.append(h)
            for c in children[h]:
                if c >= 0:
                    history(c, out)

        for i, roots in enumerate(self.roots):
            successors, histories = set(), []
            for h in roots:
                history(h, histories)
                for c in children[h]:
                    if c >= 0:
                        next_public(c, successors)
            self.following.append(tuple(sorted(successors)))
            self.descendants.append(np.asarray(sorted(histories)))
            for child in successors:
                if self.parent[child] not in (-1, i):
                    raise ValueError('observation has multiple public decision parents')
                self.parent[child] = i
        self.local_rows = [np.unique(info[subset[actors[subset] >= 0]]) for subset in self.descendants]
        self.breadth_first = [self.first]
        for o in self.breadth_first:
            self.breadth_first.extend(self.following[o])
        if len(set(self.breadth_first)) != len(self.nodes):
            raise ValueError('public decision tree is incomplete')
        self.uniform = initial(game.counts, game.data[-1])[0]
        self.chance = chance
        self.structure_bytes = sum(x.nbytes for x in (*game.data[:-1], obs, self.types, self.parent,
                                                       *self.roots, *self.descendants))
        self.second_round = np.zeros(len(self.nodes), dtype=bool)
        for o in self.breadth_first[1:]:
            a = self.parent[o]
            is_board = any(actors[c] == -2 and any(obs[d] == o for d in children[c] if d >= 0)
                           for h in self.roots[a] for c in children[h] if c >= 0)
            self.second_round[o] = is_board or self.second_round[a]

    def score(self, p):
        response = best_responses(p, self.game.data)
        # Negamix's reference tree uses two chips per BB. SoG reports
        # thousandths of the chip per hand and half-NashConv.
        return float(response.sum()*1000.)


@njit
def profile_values(p, tree):
    children, actors, info, chance, payoff = tree[:5]
    value = payoff.copy()
    for h in range(len(actors)-1, -1, -1):
        actor = actors[h]
        if actor != -1:
            value[h] = 0.
            for a in range(children.shape[1]):
                child = children[h, a]
                if child < 0:
                    break
                prob = chance[child]/chance[h] if actor == -2 else p[info[h], a]
                value[h] += prob*value[child]
    return np.stack((value, -value))


@njit
def reach_prefix(p, roots, all_nodes, entry, expanded, obs, tree):
    children, actors, info = tree[:3]
    reached = np.zeros(len(actors), dtype=np.bool_)
    reach = np.zeros((len(actors), 2))
    for k in range(len(roots)):
        h = roots[k]
        reached[h] = True
        reach[h] = entry[k]
    for h in all_nodes:
        if not reached[h]:
            continue
        actor = actors[h]
        if actor == -1 or (actor >= 0 and not expanded[obs[h]]):
            continue
        for a in range(children.shape[1]):
            child = children[h, a]
            if child < 0:
                break
            reached[child] = True
            reach[child] = reach[h]
            if actor >= 0:
                reach[child, actor] *= p[info[h], a]
    return reach, reached


@njit
def prefix_backup(p, all_nodes, reach, reached, expanded, obs, tree, leaves):
    children, actors, info, chance, payoff = tree[:5]
    strategic = np.zeros_like(p)
    mass = np.zeros(len(p))
    v = np.zeros((2, len(actors)))
    for h in all_nodes[::-1]:
        if not reached[h]:
            continue
        actor = actors[h]
        if actor == -1:
            v[0, h], v[1, h] = payoff[h], -payoff[h]
        elif actor >= 0 and not expanded[obs[h]]:
            v[:, h] = leaves[:, h]
        else:
            if actor >= 0:
                i = info[h]
                factor = chance[h]*reach[h, 1-actor]
                mass[i] += factor
            for a in range(children.shape[1]):
                child = children[h, a]
                if child < 0:
                    break
                if actor == -2:
                    prob = chance[child]/chance[h]
                else:
                    prob = p[i, a]
                    strategic[i, a] += factor*v[actor, child]
                for seat in range(2):
                    v[seat, h] += prob*v[seat, child]
    return v, strategic, mass


@njit
def average_rows(total, fallback, counts):
    result = fallback.copy()
    for i, n in enumerate(counts):
        mass = total[i, :n].sum()
        if mass > 0.:
            result[i, :n] = total[i, :n]/mass
    return result
