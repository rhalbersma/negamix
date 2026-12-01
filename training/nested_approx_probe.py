"""Approximate continuation messages: conservative envelopes and error ledgers (Case E).

SPDX-License-Identifier: BSL-1.0.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game
from generic_neural_cfr import features, readout
from generic_neural_tree import best_responses, policy
import negamix_nested as nn
from nested_fixtures import random_game


def micro(v):
    return max(0., float(np.sum(v)))*.5e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    cases = [(f'random{s}', random_game(s, hidden=.4, depth=4), None) for s in range(20)]
    for name in ('kuhn', 'leduc'):
        game = load_game(name)
        w, b, f, inv, _ = features(game.observations, 0)
        with np.load(args.inputs/f'{name}-cfr+-neural-s0.npz') as cp:
            for kind in ('average', 'regret'):
                cases.append((f'{name}-{kind}', game, readout(game, cp[kind], f, True, 2e-13)))
    rows = []
    for name, game, p in cases:
        if p is None:
            p = policy(rng.random((len(game.counts), game.data[-1])), game.counts)
        base = best_responses(p, game.data)
        exact, s0 = nn.run_nested(game, p, 1, 8, mode='tight')
        for floor in (1e-4, 1e-3, 1e-2, 1e-1):
            for ledger in (False, True):
                out, s = nn.run_nested(game, p, 1, 8, mode='tight', approximate=(floor, ledger))
                rise = best_responses(out, game.data) - base
                assert np.all(rise <= s.stats.ledger + 1e-12)
                if not ledger:
                    assert np.all(rise <= 1e-12)
                rows.append(dict(case=name, floor=floor, ledger=ledger, baseline_micro=micro(base),
                                 exact_micro=micro(best_responses(exact, game.data)),
                                 deployed_micro=micro(base+rise), accepted=s.stats.accepted,
                                 exact_accepted=s0.stats.accepted,
                                 nonzero_fraction=s.stats.pruned_nonzeros/max(1, s0.stats.map_nonzeros),
                                 ledger_units=s.stats.ledger, max_rise_units=float(rise.max()),
                                 violated=bool(rise.max() > 1e-12)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=1))
    for floor in (1e-4, 1e-3, 1e-2, 1e-1):
        for ledger in (False, True):
            sel = [r for r in rows if r['floor'] == floor and r['ledger'] == ledger]
            print(floor, 'ledger' if ledger else 'conservative',
                  'accepted/exact %.2f' % (sum(r['accepted'] for r in sel)/max(1, sum(r['exact_accepted'] for r in sel))),
                  'nnz %.2f' % np.median([r['nonzero_fraction'] for r in sel]),
                  'violations', sum(r['violated'] for r in sel),
                  'max rise/ledger %.3g' % max([r['max_rise_units']/r['ledger_units'] for r in sel
                                               if r['ledger_units'] > 0] or [0.]))


if __name__ == '__main__':
    main()
