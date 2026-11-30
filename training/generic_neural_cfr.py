"""Neural-only and tabular strategic memory for generic CFR. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import lstsq

from generic_neural_tree import best_responses, evaluate, forward, policy, realization, strategic_step


@njit
def canonical(x, counts, guard):
    limit = guard * max(1., np.abs(x).max())
    for i in range(len(x)):
        for a in range(x.shape[1]):
            if a >= counts[i] or abs(x[i,a]) <= limit:
                x[i,a] = 0.
    return x


@njit
def unpack(dense, groups, counts, actions, guard):
    x = np.empty((len(groups), actions))
    for i in range(len(groups)):
        g, c = groups[i]
        x[i] = dense[g,c*actions:(c+1)*actions]
    return canonical(x, counts, guard)


@njit
def pack(x, groups, feature_rows, columns):
    out = np.zeros((feature_rows, columns))
    actions = x.shape[1]
    for i in range(len(x)):
        g, c = groups[i]
        out[g,c*actions:(c+1)*actions] = x[i]
    return out


@njit
def fit(x, groups, design, inverse, columns):
    target = pack(x, groups, design.shape[0], columns)
    weights = inverse @ target
    residual = design @ weights - target
    return weights, np.abs(residual).max(), (residual ** 2).sum(), residual.size


@dataclass(frozen=True)
class Schedule:
    discounted: bool
    alpha: float = 1.5
    beta: float = .5
    averaging_exponent: int = 2

    def __post_init__(self):
        if self.averaging_exponent not in (0, 1, 2):
            raise ValueError('averaging power must be zero, one or two')


def features(observations, seed):
    width = max(4, int(np.ceil(len(observations) * 4 / 3)))
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(observations.shape[1], width))
    bias = rng.normal(size=width)
    design = np.ascontiguousarray(np.column_stack((np.maximum(observations@w+bias,0.),np.ones(len(observations)))))
    inverse, _, rank, singular = lstsq(design, np.eye(len(design)), lapack_driver='gelsd')
    if rank != len(design):
        raise ValueError(f'feature rank {rank} for {len(design)} public observations')
    return w, bias, design, np.ascontiguousarray(inverse), float(singular[0] / singular[-1])


@njit
def perturb(x, counts, mode, sigma, rng_seed):
    if mode == 0:
        return
    np.random.seed(rng_seed)
    for i in range(len(x)):
        row = x[i,:counts[i]]
        if mode == 2:
            shared = np.random.normal()
            for a in range(len(row)):
                row[a] *= max(0., 1. + sigma*(.9*shared + .4358898944*np.random.normal()))
        elif mode == 4:
            row *= max(0., 1. + sigma*np.random.normal())
        elif mode == 3:
            norm = np.sqrt(np.dot(row,row))
            if norm > 0.:
                row += (sigma * norm / np.sqrt(len(row))) * np.random.normal(0.,1.,len(row))
                updated = np.sqrt(np.dot(row,row))
                if updated > 0.:
                    row *= norm/updated
        else:
            for a in range(len(row)):
                if mode == 1 or mode == 7:
                    row[a] += sigma*np.random.normal()
                elif mode == 5 and row[a] == 0.:
                    row[a] = sigma
                elif mode == 6 and row[a] < 0.:
                    row[a] += sigma*np.random.normal()


@njit
def advance(memory, average, tree, groups, design, inverse, is_neural, start, end,
            discounted, alpha, beta, average_power, seed, noise_mode, sigma, guard):
    counts, seats, actions = tree[-3:]
    n = len(counts)
    columns = memory.shape[1]
    peak, square, entries = 0., 0., 0
    for index in range(start, end):
        t = index+1
        if is_neural:
            r = unpack(design@memory, groups, counts, actions, guard)
            avg = unpack(design@average, groups, counts, actions, guard)
        else:
            r, avg = memory.copy(), average.copy()
        p = policy(r, counts)
        reach = forward(p, tree)
        step = realization(p, reach, tree)
        # Exact closed forms for normalized linear or quadratic realization weights.
        average_ratio = 1./t if average_power == 0 else (
            2./(t+1) if average_power == 1 else 6.*t/((t+1)*(2.*t+1)))
        avg = (1.-average_ratio)*avg + average_ratio*step
        if noise_mode == 7:
            perturb(avg, counts, noise_mode, sigma, (seed+t*13) % 2147483647)
        canonical(avg, counts, guard)
        if is_neural:
            average, err, ss, size = fit(avg, groups, design, inverse, columns)
            peak, square, entries = max(peak,err), square+ss, entries+size
        else:
            average = avg
        positive = t**alpha / (1. + t**alpha) if discounted else 1.
        negative = t**beta / (1. + t**beta) if discounted else 1.
        for seat in range(2):
            q, _ = evaluate(p, reach, tree, seat)
            strategic_step(r, p, q, counts, seats, seat, discounted, positive, negative)
            if noise_mode != 7:
                perturb(r, counts, noise_mode, sigma, (seed+t*13+1+seat) % 2147483647)
            canonical(r, counts, guard)
            if is_neural:
                memory, err, ss, size = fit(r, groups, design, inverse, columns)
                peak, square, entries = max(peak,err), square+ss, entries+size
                r = unpack(design@memory, groups, counts, actions, guard)
            else:
                memory = r
            if seat == 0:
                p = policy(r, counts)
                reach = forward(p, tree)
    return memory, average, peak, square, entries


def initial(game, neural, design, inverse, seed, random_start):
    actions = game.data[-1]
    scores = np.zeros((len(game.counts), actions))
    if random_start:
        rng = np.random.default_rng(seed)
        for i, count in enumerate(game.counts):
            scores[i,:count] = .1 * rng.dirichlet(np.ones(count))
    if neural:
        cols = (game.groups[:,1].max()+1) * actions
        scores = fit(scores, game.groups, design, inverse, cols)[0]
    return scores, np.zeros_like(scores)


def readout(game, memory, design, neural, guard):
    if neural:
        memory = unpack(design@memory, game.groups, game.counts, game.data[-1], guard)
    return policy(memory,game.counts)


def metric(game, memory, design, neural, guard):
    reply = best_responses(readout(game,memory,design,neural,guard),game.data)
    return max(0., reply.sum()*.5e6)


def export_limits(game, design, *heads, guard):
    """Derive scalar roundoff cutoffs once from frozen heads at export time."""
    active = np.zeros((len(design), heads[0].shape[1]), dtype=np.bool_)
    actions = game.data[-1]
    for g,c in game.groups:
        active[g,c*actions:(c+1)*actions] = True
    return np.array([guard * max(1., float(np.max(np.abs((design @ w)[active]))))
                     for w in heads])


def deploy(observation, channel, count, actions, transform, bias, head, cutoff):
    """One public observation and private channel, with zero lookahead."""
    start = channel * actions
    raw = np.maximum(observation@transform+bias,0.) @ head[:-1,start:start+count]
    scores = raw + head[-1,start:start+count]
    weights = np.where(scores > cutoff, scores, 0.)
    total = weights.sum()
    return weights/total if total > 0. else np.full(count,1./count)
