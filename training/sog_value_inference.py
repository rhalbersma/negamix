"""Public belief value and policy inference for GT-CFR. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
from numba import njit


@njit
def normalized_factors(raw):
    normalized = np.zeros_like(raw)
    for seat in range(2):
        total = raw[seat].sum()
        if total > 0.:
            normalized[seat] = raw[seat]/total
    return normalized


@njit
def decode(model, obs, factors, action_count):
    bias, first, weights, second_bias, head, head_bias = model
    x = factors.reshape(6)
    h = np.maximum(0., bias[obs]+first@x)
    h = np.maximum(0., second_bias+weights@h)
    y = head_bias+head@h
    p = np.zeros((3, 3))
    for k in range(3):
        scores = y[6+k*3:6+k*3+action_count]
        likelihood = np.exp(scores-np.max(scores))
        p[k, :action_count] = likelihood/likelihood.sum()
    return y[:6].reshape((2, 3)), p


@njit
def frontier_queries(p, prior, fallback, model, observed, nodes, reached, reach, expanded,
                     tree, public, hand, root, sizes, query_clock, query_chosen, query_ranges,
                     record, rows):
    _, actors, info = tree[:3]
    present = np.zeros(len(sizes), dtype=np.bool_)
    factors = np.zeros((len(sizes), 2, 3))
    leaves = fallback.copy()
    for h in nodes:
        if reached[h] and actors[h] >= 0:
            kp = public[h]
            if kp == root or not expanded[kp]:
                present[kp] = True
                factors[kp, 0, hand[h, 0]] = reach[h, 0]
                factors[kp, 1, hand[h, 1]] = reach[h, 1]
    values = np.zeros((len(sizes), 2, 3))
    used = 0
    for kp in range(len(sizes)):
        if not present[kp]:
            continue
        r = normalized_factors(factors[kp])
        if kp != root:
            used += 1
            query_clock += 1
            if record and np.random.random()*query_clock < 1.:
                query_chosen = kp
                query_ranges = r
        if observed:
            values[kp], ranked = decode(model, kp, r, sizes[kp])
            for rank in range(3):
                prior[rows[kp, rank]] = ranked[rank]
    if observed:
        for h in nodes:
            if reached[h] and actors[h] >= 0 and not expanded[public[h]]:
                for seat in (0, 1):
                    opp = 1-seat
                    leaves[seat, h] = (values[public[h], seat, hand[h, seat]]
                                       if factors[public[h], opp].sum() > 0. else 0.)
    return leaves, used, query_clock, query_chosen, query_ranges
