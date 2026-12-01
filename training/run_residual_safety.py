"""Safe subgame resolving versus pinned-root safety on frozen and corrupted blueprints.

SPDX-License-Identifier: BSL-1.0.

1. Resolve and Maxmargin gadgets (trunk = the seat's root decision frozen at
   the blueprint) for every subgame below the root with at least two
   opponent top information sets: exact gadget LP margins, and the margins of
   CFR+ averages at powers of two up to 1024 iterations.
2. Complete-strategy versus pinned-root safety: the frozen-continuation root
   re-solve p_F (complete-safe: F(p_F) <= F(blueprint)) and its pinned loss;
   the pinned-optimal root p* combined with the blueprint continuation and its
   complete value.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game
from pinned_root import behavior, root_rows, security_lp
import residual as R


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = []
    for name in ('kuhn', 'leduc'):
        game = load_game(name)
        star = security_lp(game, 0).value
        rows = root_rows(game, 0)
        nash = R.nash_profile(game)
        pstar = behavior(game, 0, security_lp(game, 0).plan, nash)
        profiles = np.load(args.inputs/f'{name}.npz')['profiles']
        meta = json.loads((args.inputs/f'{name}.json').read_text())
        regions = R.subgames(game)
        for m, bp in zip(meta, profiles):
            F_bp = R.opponent_value(game, bp)
            pF, FF = R.frozen_root_resolve(game, bp)
            q = bp.copy()
            q[rows] = pstar[rows]
            row = dict(m, game=name, F_bp=F_bp - star, delta_bp=R.phi(game, rows, bp) - star,
                       F_frozen=FF - star, delta_frozen=R.phi(game, rows, pF) - star,
                       F_pinned_opt_bp_cont=R.opponent_value(game, q) - star, gadgets=[])
            for r, region in enumerate(regions):
                for kind in ('resolve', 'maxmargin'):
                    gad = R.resolve_gadget(game, region, bp, kind)
                    if gad is None or len(gad.tops) < 2:
                        continue
                    o = security_lp(gad.game, 0)
                    qg = behavior(gad.game, 0, o.plan,
                                  np.full((len(gad.game.counts), gad.game.data[-1]), 1./gad.game.data[-1]))
                    exact = R.gadget_strategy(gad, qg, bp)
                    trace, _ = R.solve_gadget(game, gad, bp, 1024)
                    row['gadgets'].append(dict(region=r, kind=kind, tops=int(len(gad.tops)),
                                               exact_min_margin=float(R.margins(game, gad, exact).min()),
                                               exact_F=R.opponent_value(game, exact) - star, trace=trace))
            out.append(row)
        print(name, len(out), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out))


if __name__ == '__main__':
    main()
