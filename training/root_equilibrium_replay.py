"""Deterministic matched critic sweeps. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass
from time import perf_counter

from numba import njit
import numpy as np
from scipy.special import softmax

from generic_neural_tree import evaluate, forward, strategic_step, policy, realization
from pinned_root_oracle import PinnedOracle
from root_security_geometry import components
from generic_neural_tree import best_responses


@njit
def conditional(p, tree):
    _, actors, info, chance, _, _, _, _, counts, _, _ = tree
    reach = forward(p, tree)
    q0, _ = evaluate(p, reach, tree, 0)
    q1, _ = evaluate(p, reach, tree, 1)
    mass = np.zeros(len(counts))
    for h in range(len(actors)):
        if actors[h] >= 0:
            mass[info[h]] += chance[h]*reach[h, 1-actors[h]]
    for i, m in enumerate(mass):
        if m > 0.:
            q0[i] = (q0[i]+q1[i])/m
    return q0


@dataclass(frozen=True)
class Sample:
    step: int
    current: np.ndarray
    average: np.ndarray
    elapsed: float


def orbit(game, start, method, budgets, params=(.1, 1., .05)):
    """Two seat critic sweeps per update for each method, plus reach."""
    p = start.copy()
    legal = np.arange(p.shape[1])[None, :] < game.counts[:, None]
    z = np.where(legal, np.log(np.maximum(p, 1e-300)), -np.inf)
    m = z.copy()
    r = .1*p
    avg = np.zeros_like(p)
    elapsed = 0.
    yield Sample(0, p.copy(), p.copy(), elapsed)
    budgets = set(budgets)
    eta, alpha, gamma = params
    for step in range(1, max(budgets)+1):
        start_time = perf_counter()
        avg += step**(2 if method=='dcfr' else 1)*realization(
            p, forward(p, game.data), game.data)
        if method in ('mmd', 'accelerated-mmd'):
            q = conditional(p, game.data)
            z[legal] = (z[legal]+eta*(q[legal]+alpha*m[legal]))/(1+eta*alpha)
            m[legal] = (1-gamma)*m[legal]+gamma*z[legal]
            p = softmax(z, axis=1)
        else:
            discounted = method=='dcfr'
            pos = step**1.5/(1.+step**1.5)
            neg = step**.5/(1.+step**.5)
            for s in (0, 1):
                q, _ = evaluate(p, forward(p, game.data), game.data, s)
                strategic_step(r, p, q, game.counts, game.seats, s, discounted, pos, neg)
                p = policy(r, game.counts)
        elapsed += perf_counter()-start_time
        if step in budgets:
            yield Sample(step, p.copy(), policy(avg, game.counts), elapsed)


def decomposition(o: PinnedOracle, p):
    br = best_responses(p, o.game.data)
    pinned = o.solve(p).value
    parts = components(float(br[o.seat]), o.equilibrium.value, pinned, float(-br[1-o.seat]))
    return dict(**{k: v*1e6 for k, v in parts.items()}, exploit_micro=float(.5e6*br.sum()))
