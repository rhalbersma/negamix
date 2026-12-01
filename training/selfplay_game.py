"""Generic public-state chart for neural-only self-play over T private types.

SPDX-License-Identifier: BSL-1.0.

Generalises the three-type Leduc chart of Codex's PR #49
(`belief_bootstrap_game.Benchmark`) to any number of private types per seat,
so that the same NNUE runs on the whole ladder

    MP -> RPS -> RPS* -> KP-3 -> KP-13 -> LP.

Games come from the shared adapters (`generic_leduc_games`, and the uniform
13-card Kuhn of `residual_inputs.kuhn_n`). An information set of the tree is
a pair (public observation, private type). A deal (a, b) gives both seats'
types; it is read from the first decision of each seat below the root chance
node. Public cards (Leduc's board) are part of the public observation.

Nothing here exposes a realised hidden type to a network: inputs are public
tokens and the two seats' normalised range vectors only.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
import torch

from generic_neural_tree import best_responses, forward
from residual_inputs import load_game

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc')
LABELS = dict(pennies='MP', rps='RPS', perturbed='RPS*', kuhn='KP-3', kuhn13='KP-13', leduc='LP')


@njit
def values(p, tree):
    """History values in seat-0 payoff under profile p."""
    children, actors, info, chance, payoff = tree[:5]
    result = np.empty(len(actors))
    for h in range(len(actors)-1, -1, -1):
        actor = actors[h]
        if actor == -1:
            result[h] = payoff[h]
            continue
        result[h] = 0.
        for a in range(children.shape[1]):
            child = children[h, a]
            if child < 0:
                break
            prob = chance[child]/chance[h] if actor == -2 else p[info[h], a]
            result[h] += prob*result[child]
    return result


@njit
def collect(histories, no, seats, width, types, tree, p_reach, v, joint):
    """Counterfactual (reach-weighted) values per observation, seat, type and action.

    cfv[o, s, i, 0] is the counterfactual value of type i of seat s at o, and
    cfv[o, s, i, 1 + a] that of action a (acting seat only). mass is the
    counterfactual mass (chance times opponent reach). expected is the value
    of o under the joint posterior.
    """
    children, _, _, chance_mass = tree[:4]
    cfv = np.zeros((no, 2, types, width+1))
    mass = np.zeros((no, 2, types))
    expected = np.zeros(no)
    fallback = np.zeros(no)
    weight = np.zeros(no)
    for k in range(len(histories)):
        h, obs, a, b = histories[k]
        # P(h | obs) is proportional to chance times both seats' reach. In the card games
        # this equals the joint deal posterior; in the matrix games it also accounts
        # for the row player's hidden action.
        w = chance_mass[h]*p_reach[h, 0]*p_reach[h, 1]
        expected[obs] += w*v[h]
        weight[obs] += w
        fallback[obs] += joint[obs, a, b]*v[h]
        for s in range(2):
            i = a if s == 0 else b
            m = chance_mass[h]*p_reach[h, 1-s]
            mass[obs, s, i] += m
            cfv[obs, s, i, 0] += m*(1-2*s)*v[h]
            if seats[obs] == s:
                for move in range(children.shape[1]):
                    child = children[h, move]
                    if child < 0:
                        break
                    cfv[obs, s, i, move+1] += m*(1-2*s)*v[child]
    for o in range(no):
        expected[o] = expected[o]/weight[o] if weight[o] > 0. else fallback[o]
    return cfv, mass, expected


@dataclass
class Targets:
    joint: np.ndarray        # (O, T, T) posterior over deals given both seats' reach
    reachable: np.ndarray    # (O,) positive joint mass
    weight: np.ndarray       # (O,) total joint mass
    value: np.ndarray        # (O,) expected value / scale
    cfv: np.ndarray          # (O, 2, T, A+1) counterfactual values / scale
    mass: np.ndarray         # (O, 2, T) counterfactual mass


class Chart:
    """Public observations, types, deals and exact targets for one ladder game."""

    def __init__(self, name):
        if name not in GAMES:
            raise ValueError(name)
        self.name, self.label = name, LABELS[name]
        self.game = game = load_game(name)
        self.tree = game.data
        children, owners, info, chance_mass, payoff = game.data[:5]
        self.width = game.data[-1]
        self.matrix = name in GAMES[:3]
        self.types = int(game.groups[:, 1].max()) + 1
        nobs = len(game.observations)
        self.seat = np.zeros(nobs, dtype=np.int64)
        self.legal = np.zeros((nobs, self.width), dtype=bool)
        self.row_obs, self.row_type = game.groups[:, 0].copy(), game.groups[:, 1].copy()
        for i, (obs, _) in enumerate(game.groups):
            self.seat[obs] = game.seats[i]
            self.legal[obs, :game.counts[i]] = True
        T = self.types
        self.chance = np.zeros((nobs, T, T))
        self.parent = np.full((nobs, 2), -1, dtype=np.int64)
        self.depth = np.zeros(nobs, dtype=np.int64)
        self.scale = max(1., float(np.max(np.abs(payoff))))
        histories = []

        def first_types(h):
            """Types of both seats in the subtree of h (first decision of each seat)."""
            found = [None, None]
            stack = [h]
            while stack and None in found:
                x = stack.pop()
                if owners[x] >= 0 and found[owners[x]] is None:
                    found[owners[x]] = int(game.groups[info[x]][1])
                stack.extend(int(c) for c in children[x] if c >= 0)
            return tuple(0 if f is None else f for f in found)

        def walk(h, deal, previous, depth):
            owner = owners[h]
            if owner == -1:
                return
            if owner >= 0:
                obs, typ = game.groups[info[h]]
                if deal[owner] != typ:
                    raise ValueError('deal inconsistent with the information set channel')
                self.chance[obs, deal[0], deal[1]] += chance_mass[h]
                self.parent[obs] = previous
                self.depth[obs] = depth
                histories.append((h, obs, deal[0], deal[1]))
            for a, c in enumerate(children[h]):
                if c < 0:
                    break
                walk(c, deal, (obs, a) if owner >= 0 else previous, depth + int(owner >= 0))

        if owners[0] == -2:
            for c in children[0][children[0] >= 0]:
                walk(c, first_types(c), (-1, -1), 0)
        else:
            walk(0, (0, 0), (-1, -1), 0)
        self.histories = np.asarray(histories, dtype=np.int64)
        total = self.chance.sum(axis=(1, 2), keepdims=True)
        self.prior = self.chance/total
        self.valid = self.chance > 0
        self.levels = [np.flatnonzero(self.depth == d) for d in range(self.depth.max()+1)]
        self.transitions = []
        for group in self.levels:
            valid = group[self.parent[group, 0] >= 0]
            prev, move = self.parent[valid].T
            self.transitions.append((valid, prev, move, self.seat[prev]))
        self.cfv_mask = np.zeros((nobs, 2, T, self.width+1), dtype=bool)
        for obs, s in enumerate(self.seat):
            types0 = self.valid[obs].any(axis=1)
            types1 = self.valid[obs].any(axis=0)
            for seat, ok in ((0, types0), (1, types1)):
                self.cfv_mask[obs, seat, ok, 0] = True
                if seat == s:
                    self.cfv_mask[obs, seat, ok, 1:] = self.legal[obs]
        self.tokens, self.vocabulary = self.encode()
        self.row_index = self.row_obs*T + self.row_type

    # ------------------------------------------------------------ features
    def encode(self):
        """Additive public tokens per observation and perspective seat (no private information)."""
        lookup, bags = {}, []
        for obs, x in enumerate(self.game.observations):
            for seat in (0, 1):
                keys = [('public-path', obs, seat), ('perspective', seat, bool(self.seat[obs] == seat))]
                keys.extend(('observed-bit', int(k), seat) for k in np.flatnonzero(x))
                bags.append([lookup.setdefault(k, len(lookup)) for k in keys])
        return bags, tuple(lookup)

    def bag_tensors(self, observations=None):
        obs = range(len(self.seat)) if observations is None else observations
        ids, offsets = [], [0]
        for o in obs:
            for seat in (0, 1):
                ids.extend(self.tokens[2*o + seat])
                offsets.append(len(ids))
        return torch.tensor(ids), torch.tensor(offsets[:-1])

    # ------------------------------------------------------------- arrays
    def dense(self, rows):
        out = np.zeros((len(self.seat), self.types, rows.shape[1]))
        out[self.row_obs, self.row_type] = rows
        return out

    def rows(self, dense):
        return dense[self.row_obs, self.row_type]

    def reach(self, p):
        """Own action reach of each seat's types at every observation (public tree order)."""
        reach = np.ones((len(self.seat), 2, self.types))
        dense = self.dense(p)
        for group, (valid, prev, move, seat) in zip(self.levels, self.transitions):
            reach[valid] = reach[prev]
            reach[valid, seat] *= dense[prev, :, move]
        return reach

    def ranges(self, reach):
        """Normalised per-seat range vectors (the network's private-state inputs)."""
        total = reach.sum(axis=-1, keepdims=True)
        out = np.divide(reach, total, out=np.full_like(reach, 1./self.types), where=total > 0.)
        return out.reshape(len(reach), 2*self.types)

    def posterior(self, reach):
        mass = self.chance*reach[:, 0, :, None]*reach[:, 1, None, :]
        total = mass.sum(axis=(1, 2))
        joint = np.divide(mass, total[:, None, None], out=self.prior.copy(), where=total[:, None, None] > 0.)
        return joint, total

    def targets(self, p, reach=None):
        reach = self.reach(p) if reach is None else reach
        joint, total = self.posterior(reach)
        p_reach = forward(p, self.tree)
        v = values(p, self.tree)
        cfv, mass, expected = collect(self.histories, len(self.seat), self.seat, self.width, self.types,
                                      self.tree, p_reach, v, joint)
        return Targets(joint, total > 0., total, expected/self.scale, cfv/self.scale, mass)

    def exploit(self, p):
        """Half sum of the two exact best-response values (BB/hand in Leduc, native units otherwise)."""
        return max(0., float(best_responses(p, self.tree).sum())/2.)

    def uniform(self):
        counts = self.game.counts
        p = np.zeros((len(counts), self.width))
        for i, c in enumerate(counts):
            p[i, :c] = 1./c
        return p

    def type_prior(self, seat):
        """Marginal prior of each private type of `seat` (from the root deal distribution)."""
        root = self.levels[0][0]
        joint = self.prior[root]
        return joint.sum(axis=1) if seat == 0 else joint.sum(axis=0)
