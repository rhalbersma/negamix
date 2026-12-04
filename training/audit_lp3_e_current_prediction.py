# SPDX-License-Identifier: BSL-1.0
"""Authorized tabular diagnostic: PDCFR+ prediction strength in the LP3 E-current teacher.

From the certified D-tiny fit-32 teacher, the policy step of PDCFR+ is replaced, inside this diagnostic only, by
    p  proportional to  [d(t) R + lambda g]^+
where R is the discounted cumulative regret (recursion unchanged), g the just-computed instantaneous regret (the
prediction of the next one) and d(t) = t^2.3 / (t^2.3 + 1) the predicted fade. The regret recursion, the average
accumulation, the clocks and the alternation are those of `cfr_optimizer.apply_seat` (kind 3). lambda = 1 is the
unchanged PDCFR+ teacher and is asserted bit for bit against `cfr_optimizer.advance` every round and against the
committed `tabular-none` series. Nothing here is used by any recipe.

Every round is scored exactly: current and realization-average exploitability, the consecutive-iterate mean taken
in realization-plan space, the period-two amplitude, the policy TV between consecutive iterates, the prediction
error and the regret norms the teacher runner reports.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from audit_lp3_e_current import BATCH, ROOT, WINDOW, GATE_MBB, describe_series, restored_teacher
from cfr_optimizer import SCHEDULES, advance, discount
from closed_loop_graph import MaterializedBackend
from generic_neural_tree import evaluate, forward, policy, realization

LAMBDAS = {'0': 0., '0.25': .25, '0.5': .5, '0.75': .75, '1': 1.}
AMPLITUDE_MBB = .1
TV_THRESHOLD = 1e-3


@njit
def apply_seat_lambda(p, r, average, innovation, q, weighted, counts, seats, seat,
                      alpha, damping, gamma, rt, at, lam):
    """`cfr_optimizer.apply_seat` for kind 3 (PDCFR+), with the predicted gain scaled by lam."""
    fade = ((at - 1.) / at) ** gamma
    previous_positive = discount(rt - 1, alpha, damping)
    predicted_fade = discount(rt, alpha, damping)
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
            running = previous_positive * r[i, a] + gain
            r[i, a] = max(0., running)
            running = predicted_fade * r[i, a] + lam * gain
            p[i, a] = max(0., running)
            mass += p[i, a]
        for a in range(n):
            p[i, a] = p[i, a] / mass if mass > 0. else 1. / n


@njit
def round_lambda(p, r, average, innovation, tree, alpha, damping, gamma, k, lam):
    counts, seats, _ = tree[-3:]
    for seat in (0, 1):
        reach = forward(p, tree)
        q, _ = evaluate(p, reach, tree, seat)
        weighted = realization(p, reach, tree)
        apply_seat_lambda(p, r, average, innovation, q, weighted, counts, seats, seat,
                          alpha, damping, gamma, k, k, lam)


def plan_mean(first, second, tree, counts):
    """Behaviour policy of (x_first + x_second)/2 with x the realization plans (own-reach-weighted rows)."""
    x = realization(first, forward(first, tree), tree) + realization(second, forward(second, tree), tree)
    return policy(x, counts)


def last_at_or_above(values, threshold):
    """Index of the last entry at or above the threshold (-1 if none)."""
    above = np.nonzero(np.asarray(values) >= threshold)[0]
    return int(above[-1]) if len(above) else -1


def run_lambda(state, rounds, total, lam, backend, check=None):
    """Advance `total` rounds with prediction strength lam; per-round exact diagnostics (native units)."""
    schedule = SCHEDULES['pdcfr+']
    assert schedule.kind == 3 and schedule.beta == 0.
    tree, counts, exploit = backend.game.tree, backend.counts, backend.exploit
    keys = ('current', 'average', 'plan_mean', 'tv_mean', 'tv_max', 'persistence_error', 'prediction_error',
            'gain_norm', 'regret_max', 'regret_rms', 'instant_max', 'instant_rms')
    out = {k: np.empty(total) for k in keys}
    previous_gain = state[3].copy()
    for k in range(total):
        before = state[0].copy()
        rounds += 1
        round_lambda(*state, tree, schedule.alpha, schedule.damping, schedule.gamma, rounds, lam)
        if check is not None:
            advance(check, tree, schedule, rounds - 1, rounds)
            assert all(np.array_equal(a, b) for a, b in zip(state, check)), rounds
        p, r, avg, g = state
        tv = .5*np.abs(p - before).sum(1)
        out['current'][k] = exploit(p)
        out['average'][k] = exploit(policy(avg, counts))
        out['plan_mean'][k] = exploit(plan_mean(before, p, tree, counts))
        out['tv_mean'][k], out['tv_max'][k] = tv.mean(), tv.max()
        out['persistence_error'][k] = np.sqrt(((g - previous_gain)**2).sum())
        out['prediction_error'][k] = np.sqrt(((g - lam*previous_gain)**2).sum())
        out['gain_norm'][k] = np.sqrt((g**2).sum())
        out['regret_max'][k], out['regret_rms'][k] = np.abs(r).max(), np.sqrt((r**2).mean())
        out['instant_max'][k], out['instant_rms'][k] = np.abs(g).max(), np.sqrt((g**2).mean())
        previous_gain = g.copy()
    out['rounds'] = np.arange(rounds - total + 1, rounds + 1)
    return out


def profile(values, rounds, edges):
    """Median of a per-round series between consecutive absolute-round edges."""
    return {f'{lo}-{hi}': float(np.median(values[(rounds > lo) & (rounds <= hi)])) for lo, hi in zip(edges, edges[1:])
            if np.any((rounds > lo) & (rounds <= hi))}


def summarize(seed, lam, entry, result):
    mbb = {k: 1e3*result[k] for k in ('current', 'average', 'plan_mean')}
    rounds = result['rounds']
    fit = slice(BATCH - 1, None, BATCH)
    amplitude = np.abs(np.diff(np.concatenate([[1e3*entry], mbb['current']])))
    settle = last_at_or_above(amplitude, AMPLITUDE_MBB)
    entry_round = int(rounds[0] - 1)
    edges = [entry_round, *(r for r in (5_000, 6_000, 7_000, 8_000, 9_000, 10_000, 12_000, 20_000, 50_000)
                            if entry_round < r < rounds[-1]), int(rounds[-1])]
    marks = sorted({r for r in (5_440, 7_000, 10_000, 20_000, 50_000) if r <= rounds[-1]} | {int(rounds[-1])})
    at = lambda series, r: float(series[r - entry_round - 1])
    return dict(seed=seed, lam=lam, entry_round=entry_round, horizon_round=int(rounds[-1]),
                tree_passes_per_round=4,
                current=describe_series(rounds, mbb['current'], rounds[fit], mbb['current'][fit]),
                average=dict(maximum=float(mbb['average'].max()), endpoint=float(mbb['average'][-1]),
                             at={r: at(mbb['average'], r) for r in marks}),
                current_at={r: at(mbb['current'], r) for r in marks},
                plan_mean=dict(maximum=float(mbb['plan_mean'].max()), endpoint=float(mbb['plan_mean'][-1]),
                               last_round_at_or_above=None if last_at_or_above(mbb['plan_mean'], GATE_MBB) < 0
                               else int(rounds[last_at_or_above(mbb['plan_mean'], GATE_MBB)]),
                               at={r: at(mbb['plan_mean'], r) for r in marks}),
                amplitude=dict(threshold=AMPLITUDE_MBB, maximum=float(amplitude.max()),
                               settles_after_round=int(rounds[settle]) if settle >= 0 else entry_round,
                               median_profile=profile(amplitude, rounds, edges)),
                policy_tv=dict(threshold=TV_THRESHOLD, maximum=float(result['tv_max'].max()),
                               max_settles_after_round=int(rounds[last_at_or_above(result['tv_max'], TV_THRESHOLD)])
                               if last_at_or_above(result['tv_max'], TV_THRESHOLD) >= 0 else entry_round,
                               max_profile=profile(result['tv_max'], rounds, edges),
                               mean_profile=profile(result['tv_mean'], rounds, edges)),
                prediction=dict(persistence_profile=profile(result['persistence_error'], rounds, edges),
                                used_prediction_profile=profile(result['prediction_error'], rounds, edges),
                                gain_profile=profile(result['gain_norm'], rounds, edges),
                                relative_persistence_profile=profile(
                                    result['persistence_error']/np.maximum(result['gain_norm'], 1e-300), rounds, edges)),
                certificates=dict(
                    exact_best_response_every_round=True,
                    regret_nonnegative=bool(result['regret_min'] >= 0.),
                    regret_max_profile=profile(result['regret_max'], rounds, edges),
                    regret_rms_profile=profile(result['regret_rms'], rounds, edges),
                    instant_max_profile=profile(result['instant_max'], rounds, edges),
                    instant_rms_profile=profile(result['instant_rms'], rounds, edges)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--lambdas', nargs='+', choices=tuple(LAMBDAS), default=('1', '0.5', '0'))
    parser.add_argument('--horizon', type=int, default=95_200, help='rounds after entry (5,600 fits)')
    parser.add_argument('--out', type=Path, default=ROOT/'results/calibration/lp3-e-current/prediction')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    backend = MaterializedBackend('lp3')
    base, rounds, _ = restored_teacher(args.seed)
    entry = backend.exploit(base[0])
    reference = np.load(ROOT/f'results/calibration/lp3-e-current/tabular-series-{args.seed}.npz')
    for label in args.lambdas:
        lam = LAMBDAS[label]
        state = tuple(x.copy() for x in base)
        check = tuple(x.copy() for x in base) if lam == 1. else None
        start = perf_counter()
        result = run_lambda(state, rounds, args.horizon, lam, backend, check)
        result['regret_min'] = float(state[1].min())
        seconds = perf_counter() - start
        summary = summarize(args.seed, lam, entry, result)
        summary.update(histories=int(len(backend.game.tree[1])), information_rows=int(len(backend.counts)),
                       seconds=seconds)
        if lam == 1.:
            fits = 1e3*result['current'][BATCH - 1::BATCH]
            averages = 1e3*result['average'][BATCH - 1::BATCH]
            n = min(len(fits), len(reference['none-a0-current']))
            summary['lambda1_bitwise'] = dict(
                state_vs_cfr_optimizer_every_round=True,
                current_vs_tabular_none=bool(np.array_equal(fits[:n], reference['none-a0-current'][:n])),
                average_vs_tabular_none=bool(np.array_equal(averages[:n], reference['none-a0-average'][:n])),
                fits_compared=int(n))
            assert summary['lambda1_bitwise']['current_vs_tabular_none'], 'lambda = 1 differs from tabular-none'
            assert summary['lambda1_bitwise']['average_vs_tabular_none'], 'lambda = 1 differs from tabular-none'
        np.savez_compressed(args.out/f'series-l{label}-{args.seed}.npz', fit_rounds=result['rounds'][BATCH - 1::BATCH],
                            **{k: result[k][BATCH - 1::BATCH] for k in ('current', 'average', 'plan_mean', 'tv_max',
                                                                       'persistence_error', 'prediction_error',
                                                                       'gain_norm', 'regret_max', 'instant_max')})
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
