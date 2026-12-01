"""Frozen blueprint fixtures for the residual-refinement experiments.

SPDX-License-Identifier: BSL-1.0.

Collects, per game, the PR #29/#30 frozen readouts (stages early, intermediate,
late, frozen-final; current and average heads; neural runs) and derived
fixtures: the exact Nash control and injected root errors ('flip': the costliest
pure root blunder at one private type; 'leak': 5% of that row moved to the
blunder) applied to the Nash control and to every frozen-final average.
Everything is deterministic.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game
from pinned_root import root_rows, security_lp
import residual as R
from run_nested_negamix import stage_states

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')


def collect(name, inputs):
    game = load_game(name)
    star = security_lp(game, 0).value
    rows = root_rows(game, 0)
    with gzip.open(inputs/f'{name}-raw.json.gz', 'rt') as s:
        runs = [r for r in json.load(s) if r['neural']]
    out = []
    for run in runs:
        for stage, step, kind, p, _, _ in stage_states(game, name, run, inputs/f"{run['tag']}.npz", True, False):
            out.append((dict(source='frozen', optimizer=run['optimizer'], seed=run['seed'], stage=stage, kind=kind), p))
    table = R.worst_actions(game, star)
    nash = R.nash_profile(game)
    out.append((dict(source='nash', optimizer='-', seed=-1, stage='exact', kind='nash'), nash))
    bases = [(m, p) for m, p in out if m['stage'] in ('frozen-final', 'exact') and m['kind'] in ('average', 'nash')]
    for m, p in bases:
        for corruption in ('flip', 'leak'):
            q, k, a = R.corrupt(p, rows, table, corruption)
            out.append((dict(m, source=m['source']+'+'+corruption, row=int(k), action=int(a)), q))
    return game, star, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in GAMES:
        game, star, out = collect(name, args.inputs)
        rows = root_rows(game, 0)
        meta = []
        for m, p in out:
            m = dict(m, game=name, delta=R.phi(game, rows, p) - star, F=R.opponent_value(game, p) - star)
            meta.append(m)
        np.savez_compressed(args.output/f'{name}.npz', profiles=np.stack([p for _, p in out]))
        (args.output/f'{name}.json').write_text(json.dumps(meta, indent=1))
        print(name, len(out), flush=True)


if __name__ == '__main__':
    main()
