# SPDX-License-Identifier: BSL-1.0
"""S4b: does the exact ranged saddle-gap acceptance miss strategically important typed-value errors?

Three error kinds are measured separately:
* ranged error: the conditional saddle gap of the evaluation actually used, at the actual ranges (and gap x joint mass);
* conditional typed error: per type with positive counterfactual mass, |v_used - v_LP| against an exact continuation
  LP at the same ranges (#67's ContinuationLP, secondary objective 0), and the distance to the interval spanned by
  the LP witnesses with secondary objectives -1/0/+1, split into positive-range, low-range (0 < x <= 1e-3 max) and
  zero-range types. For zero-range types the exact value is a selection (S1); the witness interval bounds it from inside;
* global strategic error: exact exploitability of the committed (current) and deployed profiles (from the runs).

Controls: the three-type game and #67's widest legal Leduc boundary (kk|K, seat 0 holding J, K entering with factor
eps), each with the reuse path (a continuation solved at one range re-evaluated at another), plus trajectories of the
S4 acceptance rules on Leduc with per-update samples of the evaluations actually committed.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from native_search import LPOracle, contiguous, load

LOW = 1e-3


def lp_typed(oracles, request):
    """Typed conditional values of both seats from LP witnesses (dict selector -> [v0, v1]); failed ones omitted."""
    out, failures = {}, {}
    for sel, oracle in oracles.items():
        try:
            out[sel] = oracle(request, 0)
        except RuntimeError as error:  # HiGHS face LP failure at extreme scaling (#67 LP code): recorded
            failures[sel] = str(error)
    return out, failures


def typed_errors(item, witnesses):
    """Per-class conditional typed error of the values used in `item` against LP witnesses."""
    classes = {'positive': [], 'low': [], 'zero': []}
    for s in (0, 1):
        x, mass, v = item[f'range{s}'], item[f'mass{s}'], item[f'values{s}']
        top = x.max() if len(x) else 0.
        for t in range(len(x)):
            if mass[t] <= 0. or not witnesses:
                continue
            refs = [w[s][t] for w in witnesses.values()]
            exact = witnesses[0][s][t] if 0 in witnesses else refs[0]
            lo, hi = min(refs), max(refs)
            kind = 'zero' if x[t] == 0. else 'low' if x[t] <= LOW * top else 'positive'
            classes[kind].append(dict(seat=s, type=t, used=float(v[t]), lp=float(exact), error=float(abs(v[t] - exact)),
                                      outside=float(max(0., lo - v[t], v[t] - hi)), mass=float(mass[t])))
    out = {}
    for kind, rows in classes.items():
        out[kind] = dict(count=len(rows), max_error=max((r['error'] for r in rows), default=0.),
                         max_outside=max((r['outside'] for r in rows), default=0.),
                         mass_weighted_error=(sum(r['error'] * r['mass'] for r in rows) / sum(r['mass'] for r in rows)
                                              if rows else 0.))
    return out


def controls(ns):
    rows = []
    info = ns.game_info('three-type')
    enter = next(o for o, path in enumerate(info['paths']) if path == (1,))
    order = ns.nested_solve('three-type', 'd1', enter, np.ones(3), np.ones(1), iterations=1)['channels0']
    zero = np.zeros(3)
    zero[order.index(0)] = 1.
    for eps in (1e-2, 1e-6):
        for present in (1, 2):
            x = zero.copy()
            x[order.index(0)] = 1. - eps
            x[order.index(present)] = eps
            r = ns.reuse_probe('three-type', 'd1', enter, zero, np.ones(1), x, np.ones(1), iterations=64, tremble=1e-2)
            u = ns.reuse_probe('three-type', 'd1', enter, zero, np.ones(1), x, np.ones(1), iterations=64, tremble=-1e-2)
            fresh = ns.nested_solve('three-type', 'd1', enter, x, np.ones(1), iterations=64)
            b = order.index(1)
            limit = -1. if present == 1 else 1.
            rows.append(dict(control='three-type', epsilon=eps, present='BC'[present - 1], reuse_gap=r['reuse_gap'],
                             floored_gap=r['trembled_gap'], uniform_tremble_gap=u['trembled_gap'], reused_B_value=r['reuse_values0'][b],
                             fresh_B_value=float(fresh['values0'][b]), positive_range_limit=limit,
                             typed_error_reused=abs(r['reuse_values0'][b] - limit)))
    linfo = ns.game_info('leduc')
    obs = next(o for o, p in enumerate(linfo['paths']) if p == (0, 0, 2))
    base = ns.nested_solve('leduc', 'round', obs, np.ones(3), np.ones(3), iterations=1)
    jack, king = base['channels0'].index(0), base['channels0'].index(2)
    zero = np.zeros(3)
    zero[jack] = 1.
    for eps in (1e-6, 1e-8):
        x = zero.copy()
        x[king] = eps
        for iterations in (256, 2048):
            r = ns.reuse_probe('leduc', 'round', obs, zero, np.ones(3), x, np.ones(3), iterations=iterations, tremble=1e-2)
            u = ns.reuse_probe('leduc', 'round', obs, zero, np.ones(3), x, np.ones(3), iterations=iterations, tremble=-1e-2)
            rows.append(dict(control='leduc kk|K| (seat 0 J, K at eps)', epsilon=eps, iterations=iterations,
                             reuse_gap=r['reuse_gap'], floored_gap=r['trembled_gap'], uniform_tremble_gap=u['trembled_gap'],
                             reused_K_deviation=r['reuse_values0'][king], lp_positive_range_limit=1.5,
                             typed_error_reused=abs(r['reuse_values0'][king] - 1.5)))
    return rows


def trajectory(ns, horizon, label, kwargs, rounds, every, oracles):
    search = ns.Search('leduc', 'materialized', horizon, 'nested', **kwargs)
    tables = {b['observation']: b for b in search.info()['boundary']}
    out = []
    for t in range(1, rounds + 1):
        search.advance(1)
        if t % every:
            continue
        items = search.last_evaluations()
        sample = dict(config=label, horizon=horizon, round=t, states=[])
        for item in items:
            b = tables[item['observation']]
            joint = float(np.sum(b['chance'] * item['range0'][b['type0']] * item['range1'][b['type1']]))
            if item.get('mode', -1) < 0:  # non-adaptive evaluator: the stored solution is the one used
                item['gap'] = item['solution_gap']
            if joint <= 0.:
                continue
            item['joint'] = joint
            request = dict(observation=item['observation'], range0=item['range0'], range1=item['range1'])
            witnesses, failures = lp_typed(oracles, request)
            sample['states'].append(dict(observation=item['observation'], mode=item['mode'], gap=item['gap'],
                                         absolute_gap=item['gap'] * item['joint'], typed=typed_errors(item, witnesses),
                                         lp_failures=list(failures)))
        sample['deployed'] = ns.exploit('leduc', search.stitch_accumulated())
        sample['current'] = ns.exploit('leduc', search.stitch(False))
        for kind in ('positive', 'low', 'zero'):
            sample[f'{kind}_max_error'] = max((s['typed'][kind]['max_error'] for s in sample['states']), default=0.)
            sample[f'{kind}_max_outside'] = max((s['typed'][kind]['max_outside'] for s in sample['states']), default=0.)
            sample[f'{kind}_count'] = sum(s['typed'][kind]['count'] for s in sample['states'])
        sample['max_gap'] = max((s['gap'] for s in sample['states']), default=0.)
        sample['sum_absolute_gap'] = sum(s['absolute_gap'] for s in sample['states'])
        out.append(sample)
        print(f"{label} {horizon} r{t}: deployed {1e3 * sample['deployed']:.3f} max gap {sample['max_gap']:.2e} "
              f"typed max error pos {sample['positive_max_error']:.3f} low {sample['low_max_error']:.3f} "
              f"zero {sample['zero_max_error']:.3f} (outside {sample['zero_max_outside']:.3f})", flush=True)
    return out


CONFIGS = {
    'always 256': dict(nested_iterations=256),
    'S3c reuse 1e-2': dict(nested_iterations=256, provisional_tolerance=1e-2),
    'fixed 16, tau 1e-2': dict(nested_iterations=256, adaptive=dict(rule=0, low=16, tolerance=1e-2)),
    'fixed 16, tau 1e-1 t^-1/2': dict(nested_iterations=256, adaptive=dict(rule=0, low=16, tolerance=1e-1, power=.5)),
    'fixed 16, tau 1e-2, typed floor 1e-2 (1e-3)': dict(nested_iterations=256, adaptive=dict(
        rule=0, low=16, tolerance=1e-2, tremble=1e-2, tremble_tolerance=1e-3)),
    'fragility 1%': dict(nested_iterations=256, adaptive=dict(rule=5, low=16, high=64, tolerance=1e-2, threshold=.01)),
}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=256)
    parser.add_argument('--every', type=int, default=32)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    result = dict(controls=controls(ns), trajectories=[])
    for row in result['controls']:
        print(row, flush=True)
    for horizon in ('round', 'd4'):
        oracles = {sel: LPOracle('leduc', horizon, selector=sel) for sel in (-1, 0, 1)}
        for label, kwargs in CONFIGS.items():
            result['trajectories'] += trajectory(ns, horizon, label, kwargs, args.rounds, args.every, oracles)
            Path(args.output).write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
