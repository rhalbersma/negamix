# SPDX-License-Identifier: BSL-1.0
"""Strategic and continuation storage of native depth-limited search per game and horizon (S2a).

For every configuration: prefix rows and their strategic bytes (four arrays + clocks), the materialized
continuation average (ORACLE: one table entry per row below the horizon, i.e. the full continuation), the
nested evaluator's strategic bytes (its continuation solver tables plus that average) and the full-depth strategic
bytes (four arrays + clocks) for comparison. The blueprint array is listed separately: a nested boundary never needs
it, and a uniform blueprint is implicit. Storage is counted in bytes from the native accounting (no runs needed).
"""

from argparse import ArgumentParser
import json
from pathlib import Path

from native_search import load

CONFIGS = {'kuhn': ('d1', 'd2'), 'kuhn13': ('d1', 'd2'), 'leduc': ('d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'round'),
           'ld6': ('d2', 'd4', 'd6', 'd8')}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    rows = []
    for game, horizons in CONFIGS.items():
        info = ns.game_info(game)
        full = ns.Search(game, 'procedural', 'full', 'profile').memory()
        for horizon in horizons:
            s = ns.Search(game, 'procedural', horizon, 'nested', nested_iterations=1)
            m, i = s.memory(), s.info()
            rows.append(dict(game=game, horizon=horizon, rows=len(info['counts']), width=info['width'], blueprint=m['blueprint'],
                             histories=info['histories'], prefix_rows=i['rows'], boundary_states=len(i['boundary']),
                             boundary_histories=i['leaves'], prefix_strategic=m['strategic'],
                             continuation_average_oracle=m['continuation_average'],
                             nested_evaluator_strategic=m['evaluator_strategic'],
                             nested_evaluator_topology=m['evaluator_topology'], full_strategic=full['strategic']))
            r = rows[-1]
            print(f"{game:7s} {horizon:6s} prefix rows {r['prefix_rows']:5d}/{r['rows']:5d} prefix strategic "
                  f"{r['prefix_strategic']:9d} B  continuation average (oracle) {r['continuation_average_oracle']:9d} B  "
                  f"nested evaluator strategic {r['nested_evaluator_strategic']:9d} B  full strategic {r['full_strategic']:9d} B")
    Path(args.output).write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
