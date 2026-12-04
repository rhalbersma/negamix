"""Sampled to-leaf recursive ReBeL strategy, reach-weighted mixture and exact exploitability on LD4.
SPDX-License-Identifier: BSL-1.0.

``sampled_to_leaf`` follows upstream's to-leaf recursive evaluation (recursive_eval / recursive_solving.cc): solve
a depth-limited subgame, draw one stopping half-step t, deploy the profile at t on the subgame's decision nodes,
propagate the beliefs with that same profile, and recurse at every leaf.  Each public node is covered exactly once.

``full_profile`` maps a public-tree profile onto the information-set rows of the pinned, immutable
``ld6_public.LD6Public('ld4')`` tree, and ``exploitability`` calls its ``exploit`` (= (BR0 + BR1) / 2).
"""

import numpy as np

from generic_neural_tree import best_responses
from ld6_public import LD6Public
from lseries_kernel import HANDS, BeliefUpdater, Solver, Subgame, reaches


class LD4Profiles:
    def __init__(self, tree):
        self.tree = tree
        self.game = LD6Public('ld4')
        groups = self.game.game.groups
        self.row = {(int(o), int(c)): i for i, (o, c) in enumerate(groups)}

    def full_profile(self, sigma):
        g = self.game.game
        p = np.zeros((len(g.groups), self.game.width))
        for i, k in enumerate(g.counts):
            p[i, :k] = 1. / k
        for n, s in sigma.items():
            o = self.tree.obs[n]
            for h in range(HANDS):
                p[self.row[(int(o), h)], :s.shape[1]] = s[h]
        return p

    def exploitability(self, sigma):
        p = self.full_profile(sigma)
        return self.game.exploit(p), best_responses(p, self.game.tree)


def sampled_to_leaf(tree, oracle, sampler, rng, horizon, T, schedule='lcfr-upstream', root=0, ranges=None,
                    log=None):
    """One sampled recursive profile over the whole public tree below ``root``."""
    beliefs = BeliefUpdater(tree)
    deployed = {}
    stack = [(root, beliefs.root() if ranges is None else ranges)]
    while stack:
        node, r = stack.pop()
        sub = Subgame(tree, node, horizon)
        solver = Solver(sub, r, schedule, oracle).run(T)
        t = sampler.draw(T, rng)
        profile = solver.profile(t)
        if log is not None:
            log.append((node, t))
        deployed.update(profile)
        reach = reaches(sub, r, profile)
        for leaf in sub.leaves:
            stack.append((leaf, reach[leaf]))
    return deployed


def mixture(tree, profiles, eps=0., weights=None):
    """Reach-weighted mixture sum_k w_k x_k sigma_k / (sum_k w_k x_k + eps); upstream uses eps = 1e-6 and w = 1."""
    sub = Subgame(tree, 0)
    ones = np.ones((2, tree.hands))
    out = {}
    total = {}
    for k, sigma in enumerate(profiles):
        reach = reaches(sub, ones, sigma)
        w = 1. if weights is None else weights[k]
        for n, s in sigma.items():
            x = w * reach[n][tree.actor[n]][:, None]
            out[n] = out.get(n, 0.) + x * s
            total[n] = total.get(n, 0.) + x
    for n in out:
        d = total[n] + eps
        out[n] = np.where(d > 0., out[n] / np.where(d > 0., d, 1.), 1. / out[n].shape[1])
    return out


def enumerate_to_leaf(tree, oracle, sampler, horizon, T, schedule='lcfr-upstream', node=0, ranges=None):
    """Exact distribution of ``sampled_to_leaf``: list of (probability, profile) over every combination of draws."""
    r = np.ones((2, tree.hands)) if ranges is None else ranges
    sub = Subgame(tree, node, horizon)
    solver = Solver(sub, r, schedule, oracle).run(T)
    out = []
    for t, w in enumerate(sampler.weights(T)):
        if w <= 0.:
            continue
        profile = solver.profile(t)
        reach = reaches(sub, r, profile)
        branches = [(1., dict(profile))]
        for leaf in sub.leaves:
            below = enumerate_to_leaf(tree, oracle, sampler, horizon, T, schedule, leaf, reach[leaf])
            branches = [(p * q, {**a, **b}) for p, a in branches for q, b in below]
        out.extend((w * p, prof) for p, prof in branches)
    return out
