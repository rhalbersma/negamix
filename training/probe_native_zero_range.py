# SPDX-License-Identifier: BSL-1.0
"""Zero-range behaviour of the native nested-PDCFR+ equilibrium boundary.

1. Three-type control (#67 synthetic case) as a native game: B's selected deviation value at zero range and its
   one-sided limits with small B or C ranges.
2. #67's 90 deliberately sparse Leduc tests (15 round-cut public leaves x 2 seats x 3 supported types): the seat
   holds a single supported type, the rival holds all types; the native nested solve's conditional deviation values
   of the absent types (positive counterfactual mass, zero own range) are compared with the two LP witnesses
   (#67 secondary objectives -1 / +1 on the saddle face, results/depth-limited-recursive-reference/mechanism.json).
3. #67's widest legal path (public kk|K, seat 0 holding J, K entering at eps): native values against the LP's
   3.5 BB at zero reach and 1.5 BB down to 1e-8, for several nested budgets, with the ranged conditional gap.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from native_search import load


def three_type(ns):
    info = ns.game_info('three-type')
    enter = next(o for o, path in enumerate(info['paths']) if path == (1,))
    order = ns.nested_solve('three-type', 'd1', enter, np.ones(3), np.ones(1), iterations=1)['channels0']
    out = []
    for eps in (0., 1e-2, 1e-4, 1e-6):
        for absent in ('B', 'C'):
            x = np.zeros(3)
            x[order.index(0)] = 1. - eps
            x[order.index(1 if absent == 'B' else 2)] = eps
            r = ns.nested_solve('three-type', 'd1', enter, x, np.ones(1), iterations=64)
            mass = r['mass0']
            value = float(x @ r['best0'] / (x @ mass)) if x @ mass > 0 else None
            out.append(dict(epsilon=eps, present=absent, value=value,
                            conditional_values=[float(r['values0'][order.index(t)]) for t in range(3)],
                            gap=r['gap']))
    return out


def sparse_leduc(ns, mechanism):
    info = ns.game_info('leduc')
    index = {tuple(p): o for o, p in enumerate(info['paths'])}
    records = []
    for entry in mechanism['leduc']['entries']:
        obs = index[tuple(entry['public'])]
        seat, supported = entry['seat'], entry['supported']
        types = len(entry['selection_low'])
        ranges = [np.ones(3), np.ones(3)]
        probe = ns.nested_solve('leduc', 'round', obs, np.ones(3), np.ones(3), iterations=1)
        sizes = (len(probe['channels0']), len(probe['channels1']))
        ranges = [np.ones(sizes[0]), np.ones(sizes[1])]
        ranges[seat] = (np.arange(sizes[seat]) == supported).astype(float)
        row = dict(public=entry['public'], observation=obs, seat=seat, supported=supported,
                   lp_low=entry['selection_low'], lp_high=entry['selection_high'], lp_span=entry['span'])
        for iterations in (256, 4096):
            r = ns.nested_solve('leduc', 'round', obs, ranges[0], ranges[1], iterations=iterations)
            v = r[f'values{seat}']
            mass = r[f'mass{seat}']
            absent = [t for t in range(types) if t != supported and mass[t] > 0]
            inside, distance = [], []
            for t in absent:
                lo, hi = sorted((entry['selection_low'][t], entry['selection_high'][t]))
                inside.append(bool(lo - 1e-6 <= v[t] <= hi + 1e-6))
                distance.append(float(max(0., lo - v[t], v[t] - hi)))
            row[f'native_{iterations}'] = dict(values=v.tolist(), gap=r['gap'], absent=absent, inside=inside,
                                               outside_distance=distance,
                                               max_difference=float(max((max(abs(v[t] - entry['selection_low'][t]),
                                                                            abs(v[t] - entry['selection_high'][t]))
                                                                        for t in absent), default=0.)))
        records.append(row)
    return records


def widest(ns, mechanism):
    path = mechanism['leduc']['widest_path']
    info = ns.game_info('leduc')
    obs = next(o for o, p in enumerate(info['paths']) if list(p) == path['public'])
    seat, supported, marginal = path['seat'], path['supported'], path['marginal']
    out = []
    for iterations in (256, 2048, 20000):
        for eps in (0., 1e-2, 1e-4, 1e-6, 1e-8):
            x = [np.ones(3), np.ones(3)]
            x[seat] = (np.arange(3) == supported).astype(float)
            x[seat][marginal] = eps
            r = ns.nested_solve('leduc', 'round', obs, x[0], x[1], iterations=iterations)
            mass = r[f'mass{seat}']
            out.append(dict(iterations=iterations, epsilon=eps,
                            value_per_unit_mass=float(x[seat] @ r[f'best{seat}'] / (x[seat] @ mass)),
                            deviation=float(r[f'values{seat}'][marginal]), gap=r['gap']))
    return dict(public=path['public'], observation=obs, seat=seat, supported=supported, marginal=marginal,
                lp_path=path['path'], native=out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mechanism', default='results/depth-limited-recursive-reference/mechanism.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    mechanism = json.loads(Path(args.mechanism).read_text())
    sparse = sparse_leduc(ns, mechanism)
    summary = {}
    for it in (256, 4096):
        tests = [r for r in sparse if r[f'native_{it}']['absent']]
        inside = sum(all(r[f'native_{it}']['inside']) for r in tests)
        summary[it] = dict(tests=len(tests), all_absent_inside_lp_witness_interval=inside,
                           max_outside_distance=max(max(r[f'native_{it}']['outside_distance'], default=0.) for r in tests),
                           max_gap=max(r[f'native_{it}']['gap'] for r in tests))
    out = dict(three_type=three_type(ns), leduc_sparse_summary=summary, leduc_sparse=sparse, widest=widest(ns, mechanism))
    Path(args.output).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(dict(summary=summary, three_type=out['three_type'][:4]), indent=1))
    for r in out['widest']['native']:
        print(r)


if __name__ == '__main__':
    main()
