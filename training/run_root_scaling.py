"""Test-time scaling of pinned root-policy security on frozen PR #29 blueprints.

SPDX-License-Identifier: BSL-1.0.

For each blueprint and log-spaced work budget, record the actual Delta of the
deployed root policy (exact LP oracle, uncharged), the certified bounds, and
the charged work. Methods vary spatial depth and strategic effort
independently, compare certified root-directed control with uniform
full-depth CFR at matched work, and stress persistence, eviction and
permanent reductions.
"""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
import negamix_nested as nn
from pinned_root import pin_game, root_rows, security_lp
from root_decision import depth_limited_root, run as run_decision
from root_search import RootSearch, run_controller
from run_nested_negamix import stage_states

BUDGET = dict(pennies=3e5, rps=3e5, perturbed=3e5, kuhn=3e6, leduc=1e7)
CHUNK = dict(pennies=16, rps=16, perturbed=16, kuhn=16, leduc=8)


class DeltaOracle:
    """Exact Delta(p) of a root policy, cached by content (diagnostic, not charged)."""

    def __init__(self, game, blueprint):
        self.game, self.blueprint = game, blueprint
        self.rows = root_rows(game, 0)
        self.star = security_lp(game, 0).value
        self.cache = {}
        self.seconds = 0.

    def __call__(self, root_policy):
        key = np.round(root_policy, 15).tobytes()
        if key not in self.cache:
            t = perf_counter()
            probs = self.blueprint.copy()
            probs[self.rows] = root_policy
            self.cache[key] = security_lp(pin_game(self.game, 0, self.rows, probs).game, 0).value - self.star
            self.seconds += perf_counter() - t
        return self.cache[key]


def marks(budget):
    out, b = [], 1e3
    while b <= budget*1.0001:
        out.append(b)
        b *= np.sqrt(10.)
    return out


def trace(rd, oracle, budget):
    rows = []
    for m in marks(budget):
        pts = [q for q in rd.points if q.work <= m]
        if not pts:
            continue
        pt = pts[-1]
        rows.append(dict(budget=m, work=pt.work, seconds=pt.seconds, delta=oracle(pt.deployed),
                         upper=float(pt.upper), lower=float(pt.lower), replacements=pt.replacements))
    return rows


def blueprint_rows(game, name, p, meta, stream, nested):
    oracle = DeltaOracle(game, p)
    base = oracle(p[oracle.rows])
    full_depth = nn.region_layout(game, nn.Topology.of(game),
                                  nn.close_region(game, nn.Topology.of(game), [0]), None).depth
    depths = sorted({d for d in (1, 2, 4) if d < full_depth}) + [None]

    def emit(**row):
        stream.write(json.dumps(dict(meta, blueprint_delta=base, **row), separators=(',', ':'),
                                allow_nan=False) + '\n')

    # One-shot depth x iteration grid (PR #30 search with frozen continuation values).
    for d in depths:
        for it in [2**k for k in range(11)]:
            t = perf_counter()
            root, work = depth_limited_root(game, p, d, it, meta['optimizer'])
            emit(method='oneshot', depth=-1 if d is None else d, iterations=it, work=work,
                 seconds=perf_counter()-t, delta=oracle(root))
    budget, chunk = BUDGET[name], CHUNK[name]
    variants = [('follow', 'follow', {}),
                ('follow-evict-each', 'follow', dict(reset_every=1)),
                ('follow-evict-doubling', 'follow', dict(reset_every='doubling')),
                ('follow-depth2', 'follow', dict(depth=2)),
                ('follow-deepening', 'follow', dict(schedule=[(0, 1), (4, 2), (16, 4), (64, None)])),
                ('certified', 'certified', {}),
                ('challenger', 'challenger', {}),
                ('directed', 'directed', {})]
    for label, policy, kw in variants:
        if 'depth' in kw and kw['depth'] >= full_depth:
            continue
        t = perf_counter()
        rd = run_decision(game, p, budget, policy, meta['optimizer'], chunk=chunk, **kw)
        emit(method=label, seconds=perf_counter()-t, work_split=rd.work, trace=trace(rd, oracle, budget))
    if nested:
        # Certified complete-policy search with and without threshold requests.
        for directed in (False, True):
            t = perf_counter()
            s = RootSearch(game, p, 0, meta['optimizer'], epsilon=0., directed=directed)
            cps = run_controller(s, min(budget, 3e5 if name != 'leduc' else 3e6), 'directed', depth=1, local=4)
            emit(method='nested-requests' if directed else 'nested-plain', seconds=perf_counter()-t,
                 cutoffs=int(sum(c.cutoffs for c in cps)),
                 trace=[dict(work=c.work, upper=float(c.upper), lower=float(c.lower),
                             delta=oracle(c.candidate)) for c in cps[::max(1, len(cps)//12)] + [cps[-1]]])
    return oracle.seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', choices=GAMES_ORDER, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42, 43])
    parser.add_argument('--stages', nargs='+', default=['early', 'intermediate', 'late', 'frozen-final'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    game = load_game(args.game)
    nested = args.game in ('kuhn', 'leduc')
    started = perf_counter()
    with gzip.open(args.output/f'{args.game}-scaling.jsonl.gz', 'wt') as stream:
        with gzip.open(args.inputs/f'{args.game}-raw.json.gz', 'rt') as s:
            runs = [r for r in json.load(s) if r['neural'] and r['seed'] in args.seeds]
        for run in runs:
            for stage, step, kind, p, _, _ in stage_states(game, args.game, run,
                                                           args.inputs/f"{run['tag']}.npz", True, False):
                if stage not in args.stages:
                    continue
                meta = dict(game=args.game, optimizer=run['optimizer'], seed=run['seed'], stage=stage,
                            kind=kind)
                blueprint_rows(game, args.game, p, meta, stream, nested)
            print(run['tag'], round(perf_counter()-started, 1), flush=True)


if __name__ == '__main__':
    main()
