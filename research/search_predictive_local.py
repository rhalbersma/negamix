# SPDX-License-Identifier: BSL-1.0
"""Seeded local witness search with compressed identical action groups."""
import argparse
import json
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

SHAPES = np.array([[3, 0, 2, 5, 6, 6], [3, 2, 3, 5, 6, 6],
                   [5, 5, 6, 6, 5, 5], [6, 6, 5, 3, 0, 3], [6, 6, 6, 3, 0, 3]])
WEIGHTS = np.array([50, 47, 83, 77, 20])


def cycle(r):
    v = np.roll(r, -1, axis=1) - r
    z = np.maximum(2*r - np.roll(r, 1, axis=1), 0.)
    return v, z


def statistics(r, copies):
    v, z = cycle(r)
    mass = np.sqrt(copies) @ z
    centered = (z*v).sum(axis=0)
    h = (np.roll(z, -1, axis=1)*v).sum(axis=0)
    return centered, float(np.sum(h / np.maximum(np.roll(mass, -1), 1e-12)))


def optimize(n, starts, rng):
    best = None
    for attempt in range(starts):
        copies = np.ones(10, dtype=int)
        first = 1 + int((n-10)*rng.uniform(.1, .9))
        copies[[0, 5]] = first, n-8-first
        shift = float(rng.choice([1, 1, 1, 2, -1]))
        lifted = SHAPES*np.sqrt(WEIGHTS[:, None])
        r0 = np.vstack([lifted, rng.uniform(.03, .4)*np.roll(lifted, int(shift), axis=1)])
        r0 /= r0.sum() / 10

        def restart_loss(r):
            return statistics(r.reshape(10, 6), copies)[1]

        def center(r):
            return statistics(r.reshape(10, 6), copies)[0]

        res = minimize(restart_loss, r0.ravel(), method='SLSQP', bounds=[(0., 10.)]*r0.size,
                       constraints=[{'type': 'eq', 'fun': center},
                                    {'type': 'eq', 'fun': lambda r: r.sum()-10}],
                       options={'maxiter': 180, 'ftol': 1e-11})
        residual = float(np.max(np.abs(center(res.x))))
        if residual <= 5e-8 and (best is None or res.fun < best['signed_improvement']):
            best = dict(action_count=n, copies=copies.tolist(),
                        rows=res.x.reshape(10, 6).tolist(), center_residual=residual,
                        signed_improvement=float(res.fun), attempt=attempt, steps=int(res.nit))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--starts', type=int, default=3)
    parser.add_argument('--counts', type=int, nargs='+', default=[244, 128, 64, 32, 16, 10, 512, 2048])
    parser.add_argument('--seed', type=int, default=8801)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    for count in args.counts:
        start = perf_counter()
        best = optimize(count, args.starts, rng)
        print(json.dumps(dict(count=count, starts=args.starts, seed=args.seed,
                              seconds=perf_counter()-start, best=best)), flush=True)


if __name__ == '__main__':
    main()
