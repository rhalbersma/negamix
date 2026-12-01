"""Exact matrix convergence ladder. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import json
from pathlib import Path
import time

from numba import njit
import numpy as np


GAMES = {
    'pennies': np.array([[1., -1.], [-1., 1.]]),
    'rps': np.array([[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]]),
    'perturbed': (np.array([[0., -3., 3.], [3., 0., -1.], [-3., 1., 0.]]) + 3) / 6,
}
THRESHOLDS = 10. ** -np.arange(1, 7)


@njit
def log_normalize(x):
    shift = x - x.max()
    return shift - np.log(np.exp(shift).sum())


@njit
def nashconv(a, x, y):
    return max(0., (a @ y).max() + (-(a.T @ x)).max())


@njit
def regularized_gap(a, x, y, log_x, log_y, mx, my, alpha):
    if not alpha:
        return nashconv(a, x, y) / 2
    result = 0.
    for g, p, logp, m in ((a @ y, x, log_x, mx), (-a.T @ x, y, log_y, my)):
        z = g / alpha + m
        top = z.max()
        result += alpha * (top + np.log(np.exp(z-top).sum()) + p @ (logp-m))
    return max(0., result / 2)


@njit
def advance(a, algorithm, neural, basis, inverse, x, y, lx, ly, mx, my, rx, ry, sums, mass,
            start, stop, horizon, first, last_failure, window, report, metrics, output):
    for t in range(start, stop):
        g0, g1 = a @ y, -(a.T @ x)
        alpha = .2 if algorithm == 1 else 1.
        eta = .2 if algorithm == 1 else .1
        if algorithm == 0:
            alpha, eta = 0., .1
        if algorithm == 2:
            alpha = eta = .5 / (max(1, t) ** .25)
        change = projection_error = 0.
        if t > 0:
            old_x, old_y = x, y
            if algorithm == 5:
                rx = np.maximum(0., rx + g0 - x @ g0)
                x = rx / rx.sum() if rx.sum() else np.ones_like(x) / len(x)
                g1 = -(a.T @ x)
                ry = np.maximum(0., ry + g1 - y @ g1)
                y = ry / ry.sum() if ry.sum() else np.ones_like(y) / len(y)
            else:
                lx = log_normalize((lx + eta * (alpha * mx + g0)) / (1 + eta * alpha))
                ly = log_normalize((ly + eta * (alpha * my + g1)) / (1 + eta * alpha))
                if algorithm == 3:
                    mx = log_normalize(.95 * mx + .05 * lx)
                    my = log_normalize(.95 * my + .05 * ly)
                elif algorithm == 4:
                    mx = log_normalize(.95 * mx + .05 * np.log(np.maximum(old_x, 1e-300)))
                    my = log_normalize(.95 * my + .05 * np.log(np.maximum(old_y, 1e-300)))
                x, y = np.exp(lx), np.exp(ly)
            if neural:
                desired = np.log(np.maximum(np.stack((x, y)), 1e-300))
                fitted_logits = basis @ (inverse @ desired)
                projected_x = log_normalize(fitted_logits[0])
                projected_y = log_normalize(fitted_logits[1])
                next_x, next_y = np.exp(projected_x), np.exp(projected_y)
                projection_error = max(np.abs(next_x - x).max(), np.abs(next_y - y).max())
                x, y = next_x, next_y
                lx, ly = projected_x, projected_y
            change = .25 * (np.abs(x-old_x).sum() + np.abs(y-old_y).sum())
        w = t+1 if algorithm == 5 else 1
        sums[0] += w*x
        sums[1] += w*y
        mass += w
        current = nashconv(a, x, y) / 2
        average = nashconv(a, sums[0]/mass, sums[1]/mass) / 2
        metrics[0] = min(metrics[0], current)
        metrics[1] = min(metrics[1], average)
        for i in range(2):
            value = current if i == 0 else average
            if t >= window:
                metrics[2+i] = max(metrics[2+i], value)
            for j in range(len(THRESHOLDS)):
                if value <= THRESHOLDS[j] and first[i, j] < 0:
                    first[i, j] = t
                if value > THRESHOLDS[j]:
                    last_failure[i, j] = t
        if t % report == 0 or t == horizon:
            qre = regularized_gap(a, x, y, lx, ly, mx, my, alpha) if algorithm != 5 else np.nan
            output.append((t, current, average, qre, change, projection_error))
    return x, y, lx, ly, mx, my, rx, ry, mass


def run(game, method, seed, steps, out, neural=False):
    a = GAMES[game]
    k = len(a)
    rng = np.random.default_rng(seed)
    if game == 'pennies':
        p = np.array([[.9, .1], [.7, .3]])
    elif seed == 42:
        p = np.array([[.64, .25, .11], [.18, .63, .19]])
    else:
        p = rng.dirichlet(np.array([4., 2., 1.]), size=2)
    magnet = np.ones_like(p) / k
    if game == 'rps' and method in ('moving-paper', 'moving-code'):
        magnet = np.array([[.6, .25, .15], [.2, .2, .6]])
    if method == 'moving-biased':
        magnet = p.copy()
    methods = ['mirror', 'fixed', 'anneal', 'moving-paper', 'moving-code', 'cfr+']
    index = 3 if method == 'moving-biased' else methods.index(method)
    x, y = p.copy()
    lx, ly = np.log(p)
    mx, my = np.log(magnet)
    rx, ry = np.zeros_like(p)
    sums = np.zeros_like(p)
    first = np.full((2, 6), -1, dtype=np.int64)
    failure = first.copy()
    metrics = np.array([np.inf, np.inf, 0., 0.])
    timings = np.full((2, 6), np.nan)
    state = x, y, lx, ly, mx, my, rx, ry, 0.
    # Fixed tanh hidden map with rank two. Solve the output layer exactly.
    input_weights = rng.normal(0, .1, (2, 2)) + np.eye(2)
    basis = np.ascontiguousarray(np.tanh(input_weights))
    inverse = np.ascontiguousarray(np.linalg.inv(basis))
    # Compile outside the recorded run using an empty chunk.
    advance(a, index, neural, basis, inverse, *state[:-1], sums, state[-1], 0, 0, steps, first, failure,
            0, 100, metrics, [(0, 0., 0., 0., 0., 0.)])
    begin = time.perf_counter()
    with (out / 'curve.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['iteration', 'payoff_vector_evaluations', 'seconds', 'current_exploitability',
                         'average_exploitability', 'current_nashconv', 'average_nashconv',
                         'regularized_gap', 'mean_policy_tv', 'max_projection_error'])
        for start in range(0, steps + 1, 200):
            stop = min(start + 200, steps + 1)
            rows = [(0, 0., 0., 0., 0., 0.)]
            state = advance(a, index, neural, basis, inverse, *state[:-1], sums, state[-1], start, stop, steps, first,
                            failure, steps - min(1000, steps // 4), max(20, steps // 100),
                            metrics, rows)
            elapsed = time.perf_counter() - begin
            timings[(first >= 0) & ~np.isfinite(timings)] = elapsed
            for t, c, avg, reg, tv, error in rows[1:]:
                writer.writerow([t, 2*t, elapsed, c, avg, 2*c, 2*avg, reg, tv, error])
    x,y = state[:2]
    averaged = sums / state[-1]
    def replies(p0, p1):
        return [int(np.argmax(a @ p1)), int(np.argmax(-(a.T @ p0)))]
    if neural:
        final_head = inverse @ np.log(np.maximum(np.stack((x, y)), 1e-300))
        average_head = inverse @ np.log(np.maximum(averaged, 1e-300))
        decoded = basis @ average_head
        decoded = np.stack([np.exp(log_normalize(row)) for row in decoded])
        np.testing.assert_allclose(decoded, averaged, atol=1e-14)
        np.savez_compressed(out/'neural.npz', hidden=input_weights, current_head=final_head,
                            average_head=average_head)
    summary = dict(game=game, method=method, seed=seed, matrix=a.tolist(),
                   representation='float64 fixed tanh + exact trainable output' if neural else 'tabular',
                   trainable_parameters=2*k if neural else 0,
                   initial_policy=p.tolist(), initial_magnet=magnet.tolist(), iterations=steps,
                   seconds=time.perf_counter()-begin, first_iteration=first.tolist(),
                   first_time_upper_bound_seconds=[[float(v) if np.isfinite(v) else None for v in t] for t in timings],
                   last_failure=failure.tolist(), best=metrics[:2].tolist(),
                   trailing_max=metrics[2:].tolist(), final=[nashconv(a,x,y)/2,nashconv(a,*averaged)/2],
                   final_policy=[x.tolist(),y.tolist()], average_policy=averaged.tolist(),
                   best_responses=replies(x,y), average_best_responses=replies(*averaged),
                   final_magnet=[np.exp(state[4]).tolist(),np.exp(state[5]).tolist()])
    (out / 'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(game,method,seed,summary['final'],summary['trailing_max'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', choices=GAMES)
    parser.add_argument('method', choices=['mirror','fixed','anneal','moving-paper','moving-code','moving-biased','cfr+'])
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--neural', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.game,args.method,args.seed,args.steps,args.output,args.neural)


if __name__ == '__main__':
    main()
