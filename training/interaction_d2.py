# SPDX-License-Identifier: BSL-1.0
"""Exact pairwise interaction diagnostic for single-state D2 (S3b item, small and exact).

For a few deployed Leduc profiles, D2 is computed at every public state; for the top-k states, every same-seat pair
is re-chosen jointly (one LP over both states' rows) and the joint reduction is compared with the sum of the single
reductions. interaction = joint - (single_a + single_b): positive means a vulnerability that needs both states
re-chosen together (single-state D2 misses part of it); negative means overlapping (substitutable) repairs.
Pairs of states with different acting seats have two defenders and are outside this single-defender LP.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from d2_oracle import D2Oracle
from native_search import label, load


def profiles(ns):
    out = {}
    s = ns.Search('leduc', 'materialized', 'full', 'profile')
    s.advance(64)
    out['full depth, 64 rounds'] = s.stitch(True)
    s = ns.Search('leduc', 'materialized', 'd2', 'profile')
    s.advance(256)
    out['fixed-profile d2, 256 rounds'] = s.stitch(True)
    for h, r in (('round', 256), ('d4', 1024)):
        s = ns.Search('leduc', 'materialized', h, 'nested')
        s.advance(r)
        out[f'nested {h}, {r} rounds (deployed average)'] = s.stitch_accumulated()
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--top', type=int, default=8)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    oracle = D2Oracle('leduc')
    rows = []
    for name, p in profiles(ns).items():
        e = ns.exploit('leduc', p)
        d2, failures = oracle.d2(p)
        top = [int(o) for o in np.argsort(-np.nan_to_num(d2, nan=-1.), kind='stable')[:args.top]]
        pairs = oracle.pairwise(p, top)
        positive = [x for x in pairs if 'joint' in x and x['interaction'] > 1e-9]
        rows.append(dict(profile=name, exploit=e, failures=failures,
                         top=[[o, label('leduc', oracle.paths[o]), float(d2[o]), int(oracle.obs_seat[o])] for o in top],
                         pairs=pairs, positive_interactions=len(positive),
                         max_interaction=max((x['interaction'] for x in pairs if 'joint' in x), default=None),
                         min_interaction=min((x['interaction'] for x in pairs if 'joint' in x), default=None)))
        r = rows[-1]
        print(f"{name}: E {1e3 * e:.3f} mBB, top D2 {[(o, l, round(1e3 * v, 3)) for o, l, v, _ in r['top'][:4]]}, "
              f"{len(pairs)} same-seat pairs, {len(positive)} with joint > sum, interaction range "
              f"[{r['min_interaction']}, {r['max_interaction']}]", flush=True)
    rows.append(dict(detector=oracle.work()))
    Path(args.output).write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
