"""Safe residual refinement on frozen and corrupted blueprints.

SPDX-License-Identifier: BSL-1.0.

For every blueprint of residual_inputs.py and every method below, run the
anytime controller to the game's budget and evaluate every deployed root
policy with the exact LP oracle. Records: Delta(deployed) at every decision
point (the raw candidate's Delta for 'raw' methods), certified upper bounds,
global exploitability of the deployed witness, the work split between search
and certification, memory of optimizer state, and per-type marginal losses
at decade budgets.
"""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from residual_inputs import load_game
from pinned_root import root_rows, security_lp
import residual as R

FULL = {'G': .4, 'P': .3, 'B': .3}
EPS = (1e-6, 1e-5, 1e-4)
METHODS = [
    ('cfr+/raw', 'cfr+', 'raw', 0., None, {}),
    ('dcfr/raw', 'dcfr', 'raw', 0., None, {}),
    ('cfr+-prior/raw', 'cfr+-prior', 'raw', 0., None, {}),
    ('mmd-blueprint/raw', 'mmd-blueprint', 'raw', 0., None, {}),
    ('mmd-moving/raw', 'mmd-moving', 'raw', 0., None, {}),
    ('cfr+/strict', 'cfr+', 'strict', 0., {'G': .5, 'P': .5}, {}),
    ('full/strict', 'cfr+', 'strict', 0., FULL, {}),
    *[(f'bundle/absolute@{e:g}', 'none', 'absolute', e, {'B': 1.}, {}) for e in EPS],
    *[(f'cfr+/union@{e:g}', 'cfr+', 'union', e, {'G': .5, 'P': .5}, {}) for e in EPS],
    *[(f'full/union@{e:g}', 'cfr+', 'union', e, FULL, {}) for e in EPS],
    ('full/anchored@1e-05', 'cfr+', 'anchored', 1e-5, FULL, {}),
    ('full/absolute@1e-05', 'cfr+', 'absolute', 1e-5, FULL, {}),
    ('full/ledger@1e-05', 'cfr+', 'ledger', 1e-5, FULL, {}),
    ('full/union-plain@1e-05', 'cfr+', 'union', 1e-5, FULL, dict(rowwise=False, trust=False)),
    ('mmd-full/union@1e-05', 'mmd-blueprint', 'union', 1e-5, FULL, {}),
]
BUDGET = {'pennies': 1e5, 'rps': 1e5, 'perturbed': 1e5, 'kuhn': 1e6, 'leduc': 1e7, 'kuhn13': 1e7}
KINDS = ('anchor', 'candidate', 'bundle', 'rowwise', 'trust', 'raw')


def memory(res):
    """Bytes of persistent optimizer state held by the controller."""
    total = 0
    gen = res.gen
    if gen is not None:
        st = getattr(getattr(gen, 'stream', None), 'state', None)
        if st is not None:
            total += sum(getattr(st, n).nbytes for n in ('regrets', 'average', 'weights', 'rowsteps'))
        total += gen.witness.nbytes*2
    if res.P.state is not None and 'P' in res.weights:
        total += sum(getattr(res.P.state, n).nbytes for n in ('regrets', 'average', 'weights', 'rowsteps'))
    if res.bundle is not None:
        total += sum(c.nbytes + 8 for c, _ in res.bundle.cuts)
    return int(total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', choices=tuple(BUDGET), required=True)
    parser.add_argument('--shard', default='0/1')
    args = parser.parse_args()
    k, n = map(int, args.shard.split('/'))
    game = load_game(args.game)
    star = security_lp(game, 0).value
    rows = root_rows(game, 0)
    profiles = np.load(args.inputs/f'{args.game}.npz')['profiles']
    meta = json.loads((args.inputs/f'{args.game}.json').read_text())
    budget = BUDGET[args.game]
    marks = [10**e for e in range(3, 8) if 10**e <= budget*1.001]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt') as stream:
        for j in range(k, len(profiles), n):
            bp, m = profiles[j], meta[j]
            cache = {}

            def delta(root):
                key = root.tobytes()
                if key not in cache:
                    p = bp.copy()
                    p[rows] = root
                    cache[key] = R.phi(game, rows, p) - star
                return cache[key]

            for name, gen, rule, eps, weights, kw in METHODS:
                t0 = perf_counter()
                res = R.run(game, bp, gen, rule, budget, eps=eps, weights=weights, **kw)
                seconds = perf_counter() - t0
                pts = [[p.work, delta(p.deployed), p.upper, p.u_deployed - star, KINDS.index(p.kind)]
                       for p in res.points]
                types = {}
                for b in marks:
                    sel = [p for p in res.points if p.work <= b]
                    if sel:
                        q = bp.copy()
                        q[rows] = sel[-1].deployed
                        types[str(b)] = R.type_losses(game, q, star).tolist()
                types['blueprint'] = R.type_losses(game, bp, star).tolist()
                last = res.points[-1]
                row = dict(m, method=name, generator=gen, rule=rule, epsilon=eps, budget=budget,
                           blueprint_delta=delta(bp[rows]), points=pts, types=types, seconds=seconds,
                           work_split={a: int(b) for a, b in last.work_split.items()}, anchors=res.anchors,
                           memory=memory(res), ledger=res.ledger,
                           bundle_evaluations=res.bundle.evaluations if res.bundle is not None else 0,
                           decisions=len(res.points))
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')
                stream.flush()
            print(args.game, j, m['source'], m['stage'], m['kind'], flush=True)


if __name__ == '__main__':
    main()
