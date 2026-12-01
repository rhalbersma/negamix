"""Published discounted CFR recurrences on the Negamix exact tree. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from generic_neural_tree import evaluate, forward, policy, realization


@dataclass(frozen=True)
class Schedule:
    label: str
    kind: int
    alpha: float
    beta: float
    gamma: int
    damping: float = 1.


SCHEDULES = {
    'cfr+': Schedule('cfr+', 0, 0., 0., 1),
    'dcfr': Schedule('dcfr', 1, 1.5, 0., 2),
    'dcfr+': Schedule('dcfr+', 2, 1.5, 0., 4),
    'pdcfr+': Schedule('pdcfr+', 3, 2.3, 0., 5),
    'dcfr+-reference-code': Schedule('dcfr+-reference-code', 2, 1.5, 0., 4, 1.5),
}


@njit
def discount(previous, exponent, damping):
    if previous <= 0:
        return 0.
    power = previous ** exponent
    return power / (power + damping)


@njit
def apply_seat(p, r, average, innovation, q, weighted, counts, seats, seat,
               kind, alpha, beta, gamma, damping, rt, at):
    fade = ((at - 1.) / at) ** gamma
    previous_positive = 1. if kind == 0 else discount(rt - 1, alpha, damping)
    previous_negative = discount(rt - 1, beta, 1.) if kind == 1 else previous_positive
    predicted_fade = discount(rt, alpha, damping) if kind == 3 else 1.
    for i in range(len(counts)):
        if seats[i] != seat:
            continue
        n = counts[i]
        baseline = 0.
        for a in range(n):
            baseline += p[i, a] * q[i, a]
            average[i, a] = fade * average[i, a] + weighted[i, a]
        mass = 0.
        for a in range(n):
            gain = q[i, a] - baseline
            innovation[i, a] = gain
            factor = previous_positive if r[i, a] >= 0. else previous_negative
            running = factor * r[i, a] + gain
            r[i, a] = running if kind == 1 else max(0., running)
            if kind == 3:
                running = predicted_fade * r[i, a] + gain
            p[i, a] = max(0., running)
            mass += p[i, a]
        for a in range(n):
            p[i, a] = p[i, a] / mass if mass > 0. else 1. / n


@njit
def step(p, r, average, innovation, tree, kind, alpha, beta, gamma, damping, rt, at):
    counts, seats, _ = tree[-3:]
    for seat in (0, 1):
        reach = forward(p, tree)
        q, _ = evaluate(p, reach, tree, seat)
        weighted = realization(p, reach, tree)
        apply_seat(p, r, average, innovation, q, weighted, counts, seats, seat,
                   kind, alpha, beta, gamma, damping, rt, at)

@njit
def batch(p, r, average, innovation, tree, kind, alpha, beta, gamma, damping,
          start, end, regret_clock, average_clock):
    for k in range(start + 1, end + 1):
        step(p, r, average, innovation, tree, kind, alpha, beta, gamma, damping,
             regret_clock + k, average_clock + k)


def advance(state, tree, schedule, start, end, regret_clock=0, average_clock=0):
    batch(*state, tree, schedule.kind, schedule.alpha, schedule.beta, schedule.gamma,
          schedule.damping, start, end, regret_clock, average_clock)


def state_from(p, regret_mass=.1):
    return p.copy(), regret_mass * p, np.zeros_like(p), np.zeros_like(p)
