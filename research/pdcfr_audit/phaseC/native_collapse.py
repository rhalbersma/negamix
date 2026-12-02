# SPDX-License-Identifier: BSL-1.0
"""Independent, untimed collapse-cost instrumentation on measured native trajectories."""
import argparse
import json

import negamix_cpp
import numpy as np
from numba import njit

from native_bh_benchmark import GAMES, initial, points
from safeguards import mono_lambda


@njit
def own_policy_reach(p, parent):
    reach = np.empty(len(parent))
    for i, (row, slot) in enumerate(parent):
        reach[i] = 1. if row < 0 else reach[row]*p[row, slot]
    return reach


def discount(t):
    return t**2.3 / (t**2.3+1.)


def observe(name, schedule, maximum):
    game = negamix_cpp.Game(name, 'materialized')
    meta = game.info()
    state = initial(game, meta)
    current, regret, _, innovation = state
    counts, seats = meta['counts'], meta['seats']
    legal = np.arange(meta['width'])[None, :] < counts[:, None]
    budget = negamix_cpp.PredictionBudget()
    guarded = schedule in ('b-pdcfr+', 'bh-pdcfr+')
    preferred = .5 if schedule in ('h-pdcfr+', 'bh-pdcfr+') else 1.
    z = np.zeros_like(regret)
    old_weight_and_a = np.zeros(len(seats))
    visits = set(points(maximum))
    gamma = np.zeros(2)
    W = 0.
    for t in range(1, maximum+1):
        previous_discount = discount(t-1)
        d = discount(t)
        fade = ((t-1)/t)**5
        v_squared = ((z-previous_discount*regret)**2).sum(axis=1)
        multiplier = np.full(len(seats), d/2 if preferred == .5 else 1.)
        preserved = current.copy() if guarded else None
        if guarded:
            before = budget.snapshot()[3]
            game.advance_guarded(*state, 1, budget, schedule)
            after = budget.snapshot()[3]
            rule = next(i for i, (a, b) in enumerate(zip(before, after, strict=True)) if b > a)
            if rule < 2:
                multiplier[seats == 0] = 1. if rule == 0 else d/2
            else:
                for i in np.flatnonzero(seats == 0):
                    n = counts[i]
                    multiplier[i] = mono_lambda(d*regret[i, :n], innovation[i, :n])
        else:
            game.advance(*state, t-1, t, schedule)
        z = np.maximum(0., d*regret+multiplier[:, None]*innovation)*legal
        mass = z.sum(axis=1)
        weight = np.divide(own_policy_reach(current, meta['parents']), mass,
                           out=np.zeros_like(mass), where=mass > 0.)
        a = (d+multiplier)/(2*multiplier**2)
        beta = d*d/(2*(d+multiplier))
        costs = np.maximum(0., beta*weight-fade*old_weight_and_a)*v_squared
        old_weight_and_a = a*weight
        gamma = fade*gamma+np.bincount(seats, weights=costs, minlength=2)
        W = fade*W+1.
        if t in visits:
            positive = mass > 0
            np.testing.assert_allclose(z[positive]/mass[positive, None], current[positive], atol=2e-13)
            if guarded and rule == 2:
                zero = ~positive & (seats == 0)
                np.testing.assert_array_equal(preserved[zero], current[zero])
            yield dict(game=name, schedule=schedule, rounds=t, collapse_cost_over_weight=(gamma/W).tolist(),
                       probe_average_exploit=game.exploit(game.policy(state[2])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', nargs='+', choices=GAMES, default=GAMES)
    parser.add_argument('--small', type=int, default=4000)
    parser.add_argument('--leduc', type=int, default=30000)
    parser.add_argument('--ld6', type=int, default=3000)
    args = parser.parse_args()
    for name in args.games:
        horizon = dict(leduc=args.leduc, ld6=args.ld6).get(name, args.small)
        for schedule in ('pdcfr+', 'h-pdcfr+', 'b-pdcfr+', 'bh-pdcfr+'):
            for row in observe(name, schedule, horizon):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
