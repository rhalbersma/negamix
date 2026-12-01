"""Reduced search with certified re-search versus uniform budgets. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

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
    nn.run_nested(game, nn.policy(np.ones((len(game.counts), game.data[-1])), game.counts), 1, 2,
                  reduced=1)
    with gzip.open(args.inputs/f'{args.game}-raw.json.gz', 'rt') as s:
        runs = [r for r in json.load(s) if r['neural']]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt') as stream:
        for run in runs:
            for stage, step, kind, p, _, _ in stage_states(game, args.game, run,
                                                           args.inputs/f"{run['tag']}.npz", True, False):
                if stage not in ('intermediate', 'frozen-final'):
                    continue
                base = score(p, game)
                for depth in (1, 2):
                    for budget in (4, 16):
                        for reduced in (None, 1, 0):
                            t0 = perf_counter()
                            out, session = nn.run_nested(game, p, depth, budget, run['optimizer'], True,
                                                         'gap', 'bottom-up', sweeps=4, transfer='keep',
                                                         reduced=reduced)
                            seconds = perf_counter()-t0
                            s = session.stats
                            after = score(out, game)
                            assert after <= base + 2e-6
                            stream.write(json.dumps(dict(
                                game=args.game, optimizer=run['optimizer'], seed=run['seed'], stage=stage,
                                kind=kind, depth=depth, budget=budget, reduced=reduced, sweeps=4,
                                baseline_micro=base, deployed_micro=after, seconds=seconds,
                                traversals=s.traversals, regions=s.regions, reductions=s.reductions,
                                researches=s.researches, accepted=s.accepted, rejected=s.rejected, visits=s.visits(),
                                phase_seconds=s.seconds)) + '\n')
            print(run['tag'], flush=True)


if __name__ == '__main__':
    main()
