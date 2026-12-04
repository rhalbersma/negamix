# SPDX-License-Identifier: BSL-1.0
"""Belief-capable LD6 adapter for the three-headed NegamixNNUE.

Extends the public-only `ld6_public.LD6Public` with the public-state structures that the playing network's exact
targets and diagnostics read from `belief_bootstrap_game.Benchmark`:

* private types: each player's complete own roll tuple, channel = base-6 index (`ld6.channel`); at a public state
  player s has m_s rolls and 6**m_s valid types out of `channels` = 216 (m_s = 0 means the single empty tuple);
* chance compatibility C[obs, j, k]: absolute chance mass of the deals (own rolls of seat 0, of seat 1) compatible
  with the public state; with independent dice it factorizes, C = c0 (x) c1, so the joint public belief is
  B = r0 r1^T on the valid types (`independent_chance`, used to give the strategic layer the factorized input);
* public parent (observation, action) and depth levels;
* type transitions: when a player rolls between a parent public state and a child, a child type k descends from
  the parent type k // 6 (the new roll is the least-significant base-6 digit); otherwise the type is unchanged.
  `type_prefix[obs, s, k]` stores the parent type of each child type and `inputs` propagates reaches through it;
* the decision-history list (history, public state, seat-0 type, seat-1 type) consumed by `Benchmark.targets`.
"""

import sys

import numpy as np
from numba import njit

from belief_bootstrap_game import Benchmark, Targets as GameTargets, values
from generic_neural_tree import forward
from ld6 import channel
from ld6_public import LD6Public


@njit
def collect_factored(histories, no, seats, width, channels, tree, p_reach, v, b0, b1):
    """`belief_bootstrap_game.collect` for a product posterior: joint[obs, a, b] = b0[obs, a] * b1[obs, b]."""
    children, _, _, chance_mass = tree[:4]
    cfv = np.zeros((no, 2, channels, width + 1))
    mass = np.zeros((no, 2, channels))
    expected = np.zeros(no)
    for k in range(len(histories)):
        h, obs, a, b = histories[k]
        expected[obs] += b0[obs, a]*b1[obs, b]*v[h]
        for s in range(2):
            i = a if s == 0 else b
            m = chance_mass[h]*p_reach[h, 1 - s]
            mass[obs, s, i] += m
            cfv[obs, s, i, 0] += m*(1 - 2*s)*v[h]
            if seats[obs] == s:
                for move in range(children.shape[1]):
                    child = children[h, move]
                    if child < 0:
                        break
                    cfv[obs, s, i, move + 1] += m*(1 - 2*s)*v[child]
    return cfv, mass, expected


class LD6Benchmark(LD6Public):
    posterior = Benchmark.posterior          # dense joint: diagnostics only
    feature_ranges = Benchmark.feature_ranges
    independent_chance = True

    def __init__(self, name='ld6'):
        super().__init__(name)
        game, C = self.game, self.channels
        faces, fixed = self.rules.faces, self.rules.fixed_deal
        children, owners, info, chance_mass = game.data[:4]
        payoff = game.data[4]
        self.scale = max(1., float(np.max(np.abs(payoff))))
        self.ntypes = C
        n = len(self.seat)
        self.chance = np.zeros((n, C, C))
        self.parent = np.full((n, 2), -1)
        self.depth = np.zeros(n, dtype=int)
        self.rolls = np.zeros((n, 2), dtype=int)
        for obs, public in enumerate(self.rules.public):
            if fixed:
                self.rolls[obs] = (1, 1)
                continue
            claims = len(public[0::2])
            # claimant of claim k (1-based) is seat (k-1) % 2; a claim state also counts the claimant's fresh roll
            pending = 1 if len(public) % 2 == 0 else 0
            total = claims + pending
            self.rolls[obs] = (total + 1)//2, total//2
        histories = []
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 10_000))

        def walk(h, own, previous, depth):
            owner = owners[h]
            if owner == -1:
                return
            if owner == -2:
                for a, c in enumerate(children[h]):
                    if c < 0:
                        break
                    if fixed:
                        left, right = divmod(a, faces)
                        nxt = ((left + 1,), (right + 1,))
                    else:
                        nxt = list(own)
                        roller = owners[c]
                        nxt[roller] = own[roller] + (a + 1,)
                    walk(c, tuple(nxt), previous, depth)
                return
            obs, rank = game.groups[info[h]]
            cards = (channel(own[0], faces), channel(own[1], faces))
            if cards[owner] != rank:
                raise ValueError('own-roll channel inconsistent with the information set')
            if tuple(len(x) for x in own) != tuple(self.rolls[obs]):
                raise ValueError('roll count inconsistent with the public state')
            self.chance[obs, cards[0], cards[1]] += chance_mass[h]
            self.parent[obs] = previous
            self.depth[obs] = depth
            histories.append((h, obs, *cards))
            for a, c in enumerate(children[h]):
                if c < 0:
                    break
                walk(c, own, (obs, a), depth + 1)

        walk(0, ((), ()), (-1, -1), 0)
        sys.setrecursionlimit(limit)
        self.histories = np.asarray(histories)
        total = self.chance.sum(axis=(1, 2), keepdims=True)
        self.prior = self.chance/total
        # marginal chance masses: C[obs] = c0 (x) c1 / sum C (verified to factorize in test_ld6_nnue)
        self.chance_factors = (self.chance.sum(axis=2), self.chance.sum(axis=1)/total[:, :, 0])
        self.valid = self.chance > 0
        self.levels = [np.flatnonzero(self.depth == d) for d in range(self.depth.max() + 1)]
        self.type_prefix = np.tile(np.arange(C), (n, 2, 1))
        for obs in range(n):
            prev = self.parent[obs, 0]
            if prev < 0:
                continue
            for s in (0, 1):
                grow = self.rolls[obs, s] - self.rolls[prev, s]
                if grow not in (0, 1):
                    raise ValueError('a public edge adds at most one roll per player')
                if grow:
                    self.type_prefix[obs, s] = np.arange(C)//faces
        self.cfv_mask = np.zeros((n, 2, C, self.width + 1), dtype=bool)
        self.cfv_mask[:, :, :, 0] = True
        for obs, s in enumerate(self.seat):
            self.cfv_mask[obs, s, :, 1:] = self.legal[obs]

    def posterior_factors(self, reach):
        """Exact product posterior: b_s = normalize(c_s * reach_s) per player, possible = both totals > 0."""
        out = []
        for s, c in enumerate(self.chance_factors):
            m = c*reach[:, s]
            t = m.sum(1, keepdims=True)
            out.append((np.divide(m, t, out=np.zeros_like(m), where=t > 0), t[:, 0] > 0))
        (b0, p0), (b1, p1) = out
        possible = p0 & p1
        return np.where(possible[:, None], b0, 0.), np.where(possible[:, None], b1, 0.), possible

    def targets(self, p, reach=None):
        """`Benchmark.targets` without forming the joint (product posterior); `joint` and `fallback` are None."""
        reach = self.inputs(p) if reach is None else reach
        b0, b1, possible = self.posterior_factors(reach)
        p_reach = forward(p, self.tree)
        v = values(p, self.tree)
        cfv, mass, expected = collect_factored(self.histories, len(self.seat), self.seat, self.width, self.channels,
                                               self.tree, p_reach, v, b0, b1)
        conditional = np.divide(cfv, mass[..., None], out=np.zeros_like(cfv), where=mass[..., None] > 0.)
        return GameTargets(None, None, possible, possible.astype(float), expected/self.scale, cfv/self.scale,
                           self.cfv_mask, conditional/self.scale, mass)

    def inputs(self, p):
        """Realization reach [N, 2, T] of every own-roll type: propagated along the public parent edge through the
        type-prefix map, times the acting seat's action probability for its parent type."""
        reach = np.ones((len(self.seat), 2, self.channels))
        dense = self.dense(p)
        for group in self.levels:
            for obs in group:
                previous, action = self.parent[obs]
                if previous < 0:
                    continue
                for s in (0, 1):
                    reach[obs, s] = reach[previous, s, self.type_prefix[obs, s]]
                actor = self.seat[previous]
                reach[obs, actor] *= dense[previous, self.type_prefix[obs, actor], action]
        return reach
