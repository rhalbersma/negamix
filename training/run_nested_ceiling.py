"""Exact per-region LP replacement as a diagnostic for nested sweeps. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

from generic_leduc_games import load_game
from generic_neural_tree import best_responses
import negamix_nested as nn
from run_nested_negamix import stage_states


def score(p, game):
    return max(0., float(best_responses(p, game.data).sum()))*.5e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', choices=('kuhn', 'leduc'), required=True)
    args = parser.parse_args()
    game = load_game(args.game)
    with gzip.open(args.inputs/f'{args.game}-raw.json.gz', 'rt') as s:
        runs = [r for r in json.load(s) if r['neural']]
    with gzip.open(args.output, 'wt') as stream:
        for run in runs:
            for stage, step, kind, p, _, _ in stage_states(game, args.game, run,
                                                           args.inputs/f"{run['tag']}.npz", True, False):
                if stage not in ('early', 'frozen-final'):
                    continue
                base = score(p, game)
                for depth in (1, 2):
                    for mode in ('tight', 'gap'):
                        for sweeps in (1, 4):
                            t0 = perf_counter()
                            out, session = nn.run_nested(game, p, depth, 1, run['optimizer'], True, mode,
                                                         'bottom-up', sweeps=sweeps, ceiling=True)
                            after = score(out, game)
                            assert after <= base + 2e-6
                            stream.write(json.dumps(dict(
                                game=args.game, optimizer=run['optimizer'], seed=run['seed'], stage=stage,
                                kind=kind, depth=depth, mode=mode, sweeps=sweeps, baseline_micro=base,
                                deployed_micro=after, seconds=perf_counter()-t0,
                                lp_seconds=session.stats.seconds.get('lp', 0.),
                                accepted=session.stats.accepted, visits=session.stats.visits())) + '\n')
            print(run['tag'], flush=True)


if __name__ == '__main__':
    main()
