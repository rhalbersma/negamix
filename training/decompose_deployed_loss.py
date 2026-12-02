# SPDX-License-Identifier: BSL-1.0
"""Decompose the deployed loss of depth-limited native search (S2a).

For a configuration (game, horizon, boundary, nested iterations) and checkpoints T, after T rounds:

1. Deployments, all exact global half-NashConv (native best responses):
   * deployed: the exact complete-strategy average (prefix realization average + continuation average of the
     solves used by the updates), the primary reference;
   * re-solve (#67's control): prefix average + a fresh nested solve at the deployed prefix ranges;
   * selection witnesses: prefix average + an exact continuation equilibrium from #67's sequence-form LP at the
     same ranges with secondary objectives -1, 0, +1 (all have the same ranged value), and a native re-solve
     with 4096 iterations.
   Hand-off (averaging) error = exploit(re-solve) - exploit(deployed). Selection spread = range of exploit over
   the exact-equilibrium witnesses (a lower bound on the selection effect at re-solve: two or three points of the
   equilibrium face).
2. Exact region split of the deployed loss: for each seat the performance-difference identity
   BR_i - u_i = sum_I x_i(I) [max_a Q^BR(I, a) - sum_a sigma(a | I) Q^BR(I, a)] (own reach under sigma,
   best-response continuation, counterfactual values), aggregated over prefix rows and over the continuation of
   each boundary state; the parts sum to 2 x exploitability (checked).
3. Boundary-evaluation error against exact continuation values, at the deployed prefix ranges and at the current
   ranges (the ranges the optimizer used): per boundary state the exact LP continuation value V* (selection
   invariant), the nested solver's best-response bounds U = sum_t x_0 B_0 and L = -sum_t x_1 B_1 (|U - L| is
   the solver gap in absolute units), and the fixed-profile value of the uniform blueprint continuation
   sum_h c x_0 x_1 u(h). Errors are absolute (game units per hand) and summed over boundary states. Typed
   per-type differences on positive-range types are reported separately: they mix evaluation error with
   selection (typed values are not unique on the equilibrium face).

What is not separable exactly: the effect of boundary-evaluation error and of selection on the optimization
trajectory itself (they compound through every update); the decomposition measures them at fixed ranges.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import LPOracle, contiguous, load, uniform
from run_native_search import loadavg
from search_diagnostics import Diagnostics


def region_split(ns, name, diag, policy, active, regions):
    """Exact performance-difference split of 2 x exploitability over prefix rows and boundary continuations."""
    own = ns.reach_statistics(name, contiguous(policy))['own']
    parts = {'prefix': [0., 0.]}
    for b in regions:
        parts[b] = [0., 0.]
    br = ns.best_responses(name, contiguous(policy))
    total = 0.
    for seat in (0, 1):
        _, q = diag.best_response(policy, seat)
        for i in np.flatnonzero(diag.seats == seat):
            n = diag.counts[i]
            gain = own[i] * (q[i, :n].max() - float(policy[i, :n] @ q[i, :n]))
            key = 'prefix' if active[i] else regions_of_row(regions, i)
            parts[key][seat] += gain
            total += gain
    return parts, total, float(sum(br))


def regions_of_row(regions, i):
    for b, rows in regions.items():
        if i in rows:
            return b
    raise KeyError(i)


def continuation_regions(info, search_info):
    paths = info['paths']
    groups = info['groups']
    active = search_info['active']
    regions = {}
    for b in search_info['boundary']:
        base = tuple(paths[b['observation']])
        rows = {int(i) for i in np.flatnonzero(~active)
                if tuple(paths[groups[i, 0]])[:len(base)] == base}
        regions[int(b['observation'])] = rows
    covered = set().union(*regions.values()) if regions else set()
    if covered != set(np.flatnonzero(~active).tolist()):
        raise RuntimeError('continuation rows are not partitioned by the boundary states')
    return regions


def lp_continuation(oracle, items, policy, selector):
    out = policy.copy()
    for item in items:
        request = dict(observation=item['observation'], range0=item['range0'], range1=item['range1'])
        model = oracle.boundary.models[oracle.keys[item['observation']]]
        answer = model.solve(oracle.reach(request), selector)
        for i, row in answer.policy:
            out[i, :len(row)] = row
            out[i, len(row):] = 0.
    return out


def evaluation_errors(ns, oracle, items, profile_items, typed=True):
    rows = []
    for item, prof in zip(items, profile_items):
        assert item['observation'] == prof['observation']
        request = dict(observation=item['observation'], range0=item['range0'], range1=item['range1'])
        model = oracle.boundary.models[oracle.keys[item['observation']]]
        exact = model.solve(oracle.reach(request), 0)
        upper = float(item['range0'] @ (item['values0'] * item['mass0']))
        lower = float(-(item['range1'] @ (item['values1'] * item['mass1'])))
        reach = oracle.reach(request)
        joint = model.chance * reach[:, 0] * reach[:, 1]
        profile_value = float(joint @ prof['history'])
        if not typed:  # a history-resolved search returns no typed values
            upper = lower = float('nan')
            typed_diff = [float('nan'), float('nan')]
        else:
            typed_diff = typed_list(item, exact)
        rows.append(dict(observation=item['observation'], joint_mass=float(joint.sum()), exact_value=exact.value,
                         nested_upper=upper, nested_lower=lower, nested_error=max(abs(upper - exact.value),
                                                                                  abs(lower - exact.value)),
                         nested_gap=upper - lower, profile_value=profile_value,
                         profile_error=abs(profile_value - exact.value), typed_positive_range_difference=typed_diff))
    nested = sum(r['nested_error'] for r in rows) if typed else None
    return dict(states=rows, nested_error=nested, nested_gap=sum(r['nested_gap'] for r in rows) if typed else None,
                profile_error=sum(r['profile_error'] for r in rows),
                typed_max=max((max(r['typed_positive_range_difference']) for r in rows), default=0.) if typed else None)


def typed_list(item, exact):
    out = []
    for s in (0, 1):
        x = item[f'range{s}']
        v = item[f'values{s}']
        vec, mass = exact.deviation[s], exact.mass[s]
        lp = np.divide(vec, mass, out=np.zeros_like(vec), where=mass > 0)
        sel = (x > 0) & (item[f'mass{s}'] > 0)
        out.append(float(np.max(np.abs(v[sel] - lp[sel]), initial=0.)))
    return out


def run(name, horizon, boundary, iterations, checkpoints, ns, out):
    info = ns.game_info(name)
    reference = np.load(f'results/native-search/reference/{name}.npz')['policy']
    diag = Diagnostics(name, reference)
    search = ns.Search(name, 'materialized', horizon, boundary, nested_iterations=iterations)
    sinfo = search.info()
    active = sinfo['active']
    regions = continuation_regions(info, sinfo)
    oracle = LPOracle(name, horizon) if regions else None
    profile = ns.Search(name, 'materialized', horizon, 'profile') if regions else None
    done = 0
    for t in checkpoints:
        search.advance(t - done)
        done = t
        current_items = None
        if oracle is not None and boundary == 'nested':
            # the values the optimizer uses at the current ranges (seat 0's update of round t + 1)
            current = search.state()['current']
            current_items = search.boundary_values(current, 0)
            current_profile = profile.boundary_values(current, 0)
        t0 = perf_counter()
        deployed = search.stitch_accumulated() if boundary == 'nested' else search.stitch(True)
        resolve = search.stitch(True)
        e_dep, e_res = ns.exploit(name, deployed), ns.exploit(name, resolve)
        parts, total, nashconv = region_split(ns, name, diag, deployed, active, regions)
        row = dict(game=name, horizon=horizon, boundary=boundary, nested_iterations=iterations, rounds=t,
                   exploit_deployed=e_dep, exploit_resolve=e_res, handoff_error=e_res - e_dep,
                   region_split=dict(parts={str(k): v for k, v in parts.items()}, total=total,
                                     nashconv=nashconv, identity_error=abs(total - nashconv)),
                   prefix_share=float(sum(parts['prefix']) / total) if total > 0 else 0.)
        res_parts, res_total, _ = region_split(ns, name, diag, resolve, active, regions)
        row['resolve_prefix_share'] = float(sum(res_parts['prefix']) / res_total) if res_total > 0 else 0.
        if oracle is not None:
            items = search.boundary_values(deployed, 0)
            witnesses, failures = {}, {}
            for sel in (-1, 0, 1):
                try:
                    witnesses[f'lp{sel:+d}'] = ns.exploit(name, contiguous(lp_continuation(oracle, items, deployed, sel)))
                except RuntimeError as error:  # HiGHS face LP infeasible at extreme scaling (#67's LP code)
                    failures[f'lp{sel:+d}'] = str(error)
            row['selection_failures'] = failures
            fine = ns.Search(name, 'materialized', horizon, 'nested', nested_iterations=4096)
            # native 4096-iteration re-solve at the same ranges
            witnesses['native4096'] = ns.exploit(name, contiguous(_native_resolve(fine, deployed, active)))
            row['selection_witnesses'] = witnesses
            lp_values = [v for k, v in witnesses.items() if k.startswith('lp')]
            row['selection_spread_lp'] = max(lp_values) - min(lp_values) if lp_values else None
            row['evaluation_at_deployed'] = evaluation_errors(ns, oracle, items, profile.boundary_values(deployed, 0),
                                                              typed=boundary == 'nested')
            if current_items is not None:
                row['evaluation_at_current'] = evaluation_errors(ns, oracle, current_items, current_profile)
        row['seconds'] = perf_counter() - t0
        row['loadavg'] = loadavg()
        out.append(row)
        sel = row.get('selection_witnesses', {})
        ev = row.get('evaluation_at_deployed', {})
        evaluation = (f"eval err nested {1e3 * ev['nested_error']:.3f} profile {1e3 * ev['profile_error']:.3f}"
                      if ev.get('nested_error') is not None else f"eval err profile {1e3 * ev.get('profile_error', 0):.3f}")
        print(f"{name} {horizon} {boundary}{iterations if boundary == 'nested' else ''} r{t}: deployed {1e3 * e_dep:.3f} "
              f"resolve {1e3 * e_res:.3f} prefix share {row['prefix_share']:.2f} "
              f"identity {row['region_split']['identity_error']:.1e} | LP witnesses "
              f"{[round(1e3 * v, 3) for v in sel.values()]} | {evaluation}", flush=True)


def _native_resolve(fine, deployed, active):
    """Prefix of `deployed` with a fresh native 4096-iteration continuation at the same prefix ranges."""
    state = fine.state()
    current = deployed.copy()
    state['current'][active] = current[active]
    fine.set_state(contiguous(state['current']), state['regret'], state['average'], state['innovation'], state['clock'], 0)
    return fine.stitch(False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    out = []
    configs = [('leduc', h, 'nested', 256) for h in ('d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'round')]
    configs += [('leduc', h, 'nested', 32) for h in ('d2', 'd4', 'round')]
    configs += [('leduc', h, 'profile', 0) for h in ('d2', 'd4', 'round')]
    configs += [('kuhn13', h, 'nested', 256) for h in ('d1', 'd2')]
    for name, horizon, boundary, iterations in configs:
        run(name, horizon, boundary, iterations, (64, 256, 1024), ns, out)
        Path(args.output).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
