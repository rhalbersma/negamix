# SPDX-License-Identifier: BSL-1.0
"""C5 F1: equilibrium-selection evidence for the (d) counterexample (results/c5-cross/selection.json).

1. Same ranges, two exact solvers. Along the independent-LP run, every continuation solve is repeated with the spec's
   G2 LP at the same ranges: both are exact equilibria (local conditional gaps <= 1e-12) with equal values (seat 0's
   counterfactual value sum_X x0 B0); where the selected plans differ, the differing rows, their total variation and
   whether each is on-path (positive own realization reach at those ranges under either plan) or off-path.
2. Mismatch split. In the own and shared modes every per-round mismatch Delta_i^t compares two continuations of the
   same solver (accumulated versus used). A boundary state is a selection jump in that round when the two have
   different on-path supports (the set of (row, action) with positive probability at rows with positive reach);
   Delta is recomputed with leaves only at jump states and only at the other states.
3. Robustness of (a)-(c), (e): the criteria under other deterministic selections: HiGHS dual simplex and interior
   point with crossover (both select as the default on F1, recorded) and presolve off with Dantzig pricing, which
   selects a different exact vertex at 40 of 60 random range pairs.
"""

import json
from pathlib import Path

import numpy as np

import c5_cross as c
import c5_g2_reference as ref

OUT = Path(__file__).resolve().parent.parent/'results'/'c5-cross'
DANTZIG = dict(presolve=False, simplex_dual_edge_weight_strategy='dantzig')


def reach(fx, k, policy, x0, x1):
    """Own realization reach of every local row (entry range of its type x own reach inside the continuation)."""
    out = np.zeros(len(fx.rows[k]))
    for seat, x in ((0, x0), (1, x1)):
        w = c.realization(fx, k, policy, seat, x)
        mask = fx.seats[fx.rows[k]] == seat
        out[mask] = w[mask].sum(1)
    return out


def support(fx, k, policy, x0, x1):
    r = reach(fx, k, policy, x0, x1)
    return frozenset((j, a) for j in np.flatnonzero(r > 0) for a in np.flatnonzero(policy[j] > 1e-12))


def same_ranges(fx, T, mode='own'):
    g = ref.G2()
    spec = c.g2_solver(fx, g)
    stats = dict(calls=0, differing_calls=0, gap_max=0., value_diff_max=0., rows_on_path=0, rows_off_path=0,
                 tv_on_path_max=0., tv_off_path_max=0., states={})

    def solver(k, x0, x1):
        p = fx.lp[k].solve(x0, x1)
        q = spec(k, x0, x1)
        stats['calls'] += 1
        a, b = fx.local.check(fx.obs[k], x0, x1, p), fx.local.check(fx.obs[k], x0, x1, q)
        m0, _ = fx.raw_mass(k, x0, x1)
        stats['gap_max'] = max(stats['gap_max'], abs(a['gap']), abs(b['gap']))
        stats['value_diff_max'] = max(stats['value_diff_max'],
                                      abs(float(x0 @ (a['values0']*m0)) - float(x0 @ (b['values0']*m0))))
        tv = .5*np.abs(p - q).sum(1)
        if tv.max() > 1e-12:
            stats['differing_calls'] += 1
            ra, rb = reach(fx, k, p, x0, x1), reach(fx, k, q, x0, x1)
            for j in np.flatnonzero(tv > 1e-12):
                on = ra[j] > 0 or rb[j] > 0
                key = 'on' if on else 'off'
                stats[f'rows_{key}_path'] += 1
                stats[f'tv_{key}_path_max'] = max(stats[f'tv_{key}_path_max'], float(tv[j]))
                s = f'obs {fx.obs[k]} row {int(fx.rows[k][j])} seat {int(fx.seats[fx.rows[k][j]])} {key}-path'
                stats['states'][s] = stats['states'].get(s, 0) + 1
        return p
    c.run(fx, T, mode, solver=solver)
    return stats


def mismatch_split(fx, T, mode, solver=None):
    rounds = []

    def observer(seat, t, leaves, used, acc, ranges):
        jump = []
        for k in range(len(fx.boundary)):
            # supports of the compared rival rows, at the rival entry range of the diagnostic
            rx0 = ranges[k] if seat == 1 else np.ones(fx.boundary[k]['types'][0])
            rx1 = ranges[k] if seat == 0 else np.ones(fx.boundary[k]['types'][1])
            jump.append(support(fx, k, used[k], rx0, rx1) != support(fx, k, acc[k], rx0, rx1))
        total = fx.max_sum(seat, merge(leaves, range(len(leaves))))
        jumps = fx.max_sum(seat, merge(leaves, [k for k in range(len(leaves)) if jump[k]]))
        rest = fx.max_sum(seat, merge(leaves, [k for k in range(len(leaves)) if not jump[k]]))
        rounds.append((seat, t, total, jumps, rest, sum(jump)))
    r = c.run(fx, T, mode, solver=solver, observer=observer)
    w = lambda seat, t: c.weight(t if seat == 0 else t + 1)
    W = r.W
    out = dict(mode=mode, T=T, mismatch=r.mismatch,
               jump_part=sum(w(s, t)*j for s, t, _, j, _, _ in rounds)/W,
               rest_part=sum(w(s, t)*q for s, t, _, _, q, _ in rounds)/W,
               rounds_with_jumps=sum(1 for *_, n in rounds if n),
               rounds=len(rounds),
               mismatch_without_jumps=sum(w(s, t)*tot for s, t, tot, _, _, n in rounds if n == 0)/W)
    return out


def merge(leaves, states):
    out = {}
    for k in states:
        for seq, v in leaves[k].items():
            out[seq] = out.get(seq, 0.) + v
    return out


def robustness(fx, Ts=(50, 200)):
    rows = []
    for method, solver in (('highs-ds', c.lp_solver(fx, 'highs-ds')), ('highs-ipm', c.lp_solver(fx, 'highs-ipm')),
                           ('dantzig', c.lp_solver(fx, 'highs', DANTZIG))):
        for T in Ts:
            trunks = {}
            for mode in c.MODES:
                r = c.run(fx, T, mode, solver=solver, record_trunk=mode in ('own', 'cross'))
                if mode in ('own', 'cross'):
                    trunks[mode] = r.trunk
                rows.append(dict(method=method, mode=mode, T=T, nc=r.nc, certificate=r.certificate,
                                 mismatch=r.mismatch, identity_error=r.identity_error,
                                 a=bool(r.nc <= r.certificate + 1e-12),
                                 b=None if mode not in ('cross', 'shared-cross') else max(d for _, _, d in r.delta_rounds) == 0.,
                                 c=None if r.identity_error is None else bool(r.identity_error <= 1e-12)))
            rows.append(dict(method=method, T=T, e=trunks['own'] == trunks['cross']))
    return rows


def third_selection(fx, n=60):
    """How often the Dantzig selection differs from the default LP and from the spec LP, all exact."""
    rng = np.random.default_rng(1)
    spec, dz = c.g2_solver(fx, ref.G2()), c.lp_solver(fx, 'highs', DANTZIG)
    out = dict(pairs=n, differs_from_default=0, differs_from_spec=0, gap_max=0.)
    for _ in range(n):
        k = int(rng.integers(len(fx.boundary)))
        x0, x1 = rng.random(2), rng.random(2)
        p = dz(k, x0, x1)
        out['gap_max'] = max(out['gap_max'], abs(fx.local.check(fx.obs[k], x0, x1, p)['gap']))
        out['differs_from_default'] += int(np.abs(p - fx.lp[k].solve(x0, x1)).max() > 1e-9)
        out['differs_from_spec'] += int(np.abs(p - spec(k, x0, x1)).max() > 1e-9)
    return out


def main():
    fx = c.load_g2()
    spec = c.g2_solver(fx, ref.G2())
    result = dict(same_ranges={m: same_ranges(fx, 200, m) for m in ('own', 'shared')},
                  split={f'{s}/{m}': mismatch_split(fx, 800, m, solver) for s, solver in (('lp', None), ('spec-lp', spec))
                         for m in ('own', 'shared')},
                  robustness=robustness(fx), third_selection=third_selection(fx))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'selection.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'robustness'}, indent=1))


if __name__ == '__main__':
    main()
