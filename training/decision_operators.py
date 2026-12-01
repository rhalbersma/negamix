"""Payoff-convention adapter for cheap root proposals. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from generic_neural_tree import forward, evaluate


@njit
def action_support(profile, tree, seat, pins):
    """Fixed legal rival, free own completion below unit-mass pinned rows."""
    _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(profile, tree)
    weights = np.zeros((len(counts), width))
    offset = 0.
    support = np.zeros_like(weights)
    reply = profile.copy()
    for h in range(len(owners)):
        if owners[h] == -1:
            i, a = seq[seat, h]
            reward = (1-2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
            if i < 0:
                offset += reward
            else:
                weights[i, a] += reward
    for i in range(len(counts)-1, -1, -1):
        if seats[i] != seat:
            continue
        if pins[i]:
            support[i] = weights[i]
            continue
        a = np.argmax(weights[i, :counts[i]])
        reply[i] = 0.
        reply[i, a] = 1.
        j, b = parent[i]
        if j < 0:
            offset += weights[i, a]
        else:
            weights[j, b] += weights[i, a]
    return offset, support, reply


@dataclass(frozen=True)
class Upper:
    """Upper bound for all root policies under the same game and context."""
    offset: float
    coefficients: np.ndarray

    def value(self, p):
        return self.offset+float(np.sum(self.coefficients*p))


class WitnessContext:
    """Use only the initial public decision and one fixed incoming unit mass."""

    def __init__(self, game, hero=0):
        self.game = game
        self.hero = hero
        observation = game.groups[np.flatnonzero(game.seats==hero)[0],0]
        self.pins = (game.groups[:,0]==observation)&(game.seats==hero)
        if np.any(game.data[7][self.pins] != -1):
            raise ValueError('witness planes require unit incoming root reach')
        self.rows = np.flatnonzero(self.pins)
        self.none = np.zeros_like(self.pins)
        self.br_passes = 0
        self.critic_passes = 0

    def upper(self, rival):
        offset, weights, _ = action_support(rival, self.game.data, self.hero, self.pins)
        self.br_passes += 1
        return Upper(offset, weights[self.rows].copy())

    def loss_reply(self, profile):
        loss, _, reply = action_support(profile, self.game.data, 1-self.hero, self.none)
        self.br_passes += 1
        return -loss, reply

    def cfv(self, profile):
        q, _ = evaluate(profile, forward(profile,self.game.data), self.game.data,self.hero)
        self.critic_passes += 1
        return q[self.rows]

    def greedy(self, profile, coefficient):
        x=profile.copy()
        for i,q in zip(self.rows,coefficient):
            if np.ptp(q[:self.game.counts[i]]) <= 2e-13:
                continue
            a=np.argmax(q[:self.game.counts[i]])
            x[i]=0.
            x[i,a]=1.
        return x

    def finite_difference(self, p, step=.02):
        actual, _ = self.loss_reply(p)
        coefficients = np.zeros_like(p[self.rows])
        for k, i in enumerate(self.rows):
            for a in range(self.game.counts[i]):
                trial=p.copy()
                trial[i]*=1-step
                trial[i,a]+=step
                score,_=self.loss_reply(trial)
                coefficients[k,a]=(score-actual)/step
        return coefficients


def shortlist(context, incumbent, directions, planes, scales=(.01,.04,.16,.64,1.)):
    candidates=[]
    for d in directions:
        goal=context.greedy(incumbent,d)
        for selected in (context.rows, *([i] for i in context.rows)):
            change=np.zeros_like(incumbent)
            change[selected]=goal[selected]-incumbent[selected]
            for t in scales:
                x=incumbent+t*change
                if planes:
                    forecast=min(plane.value(x[context.rows]) for plane in planes)
                else:
                    forecast=float(np.sum(d*x[context.rows]))
                candidates.append((forecast,x))
    return max(candidates,key=lambda pair:pair[0])


def strict_replacement(new_lower, incumbent_upper, margin=2e-10):
    """Sufficient relative certificate; a failed check is unresolved."""
    return new_lower >= incumbent_upper+margin
