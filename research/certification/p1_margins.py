# SPDX-License-Identifier: BSL-1.0
"""P1: cross-game deterrence-margin census (no neural training).

For each game, a tabular CFR+ teacher (alternating, linear averaging) is computed with
a fixed iteration budget, then every opponent path sequence into a genuine decision of
the other seat is audited: margin M, team bound T, reach r (efg.margins). Two binding
classes are reported:

  rare-binding    r < 1e-4 and T > M (the #150 class; teacher-accuracy dependent),
  strict-binding  M > 10 NashConv and T > M (teacher-limit class: by Proposition Q
                  these have r <= NashConv / M < 0.1, and r -> 0 as the teacher improves).

score = sum over a class of (1 - M/T); score_fraction divides by the number of pairs.
LD6 and Mia are not built here (see the note, section D.1).
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import efg  # noqa: E402

BUDGET = dict(pennies=2000, rps=2000, perturbed=2000, kuhn=20000, kuhn13=5000,
              lp3=20000, lp13=3000, ld4=20000)


def leak(rows, units, threshold=1e-3):
    """Potential exploitability leak (T - M)+ of rare-binding pairs, in units of the
    certification threshold scale (native / units): how far an unsupervised rare-state
    policy could move exploitability past the 1 milli gate."""
    rb = [(r['T'] - r['M']) / units for r in rows if r['rare'] and r['binding']]
    return dict(max=max(rb, default=0.), total=float(sum(rb)),
                over_threshold=sum(v > threshold for v in rb),
                over_100x_threshold=sum(v > 100 * threshold for v in rb),
                public_rare=public_rare(rows, units, threshold))


def public_rare(rows, units, threshold):
    """Pairs whose public state is avoided by EVERY steering type (max reach < 1e-4):
    no on-path input of the same public state exists for a network to generalize from."""
    best = {}
    for r in rows:
        for s in r['publics']:
            best[s] = max(best.get(s, 0.), r['reach'])
    rb = [r for r in rows if r['rare'] and r['binding'] and max(best[s] for s in r['publics']) < 1e-4]
    vals = [(r['T'] - r['M']) / units for r in rb]
    return dict(pairs=len(rb), public_states=len({s for r in rb for s in r['publics']}),
                leak_total=float(sum(vals)), leak_max=max(vals, default=0.),
                over_threshold=sum(v > threshold for v in vals))


def census(name, iterations):
    t0 = perf_counter()
    G = efg.build(name)
    x, history = efg.cfr_plus(G, iterations, check=max(1, iterations // 20))
    nc = efg.nashconv(G, x)
    rows = efg.margins(G, x)
    publics = {}
    for p in (0, 1):
        for i, hist in enumerate(G.histories[p]):
            if G.seats[p].actions[i] > 1:
                for h in hist:
                    publics.setdefault((p, h[2]), set()).add(G.seats[p].public[i])
    for r in rows:
        r['publics'] = sorted(publics[(r['seat'], r['tau'])])
    strict = [r for r in rows if r['M'] > 10 * nc and r['binding']]
    out = dict(game=name, units=G.units, histories=len(G.nodes),
               infosets=[len(s.parent) for s in G.seats], sequences=[s.sequences for s in G.seats],
               iterations=history[-1][0], nashconv=nc, nashconv_over_units=nc / G.units,
               trace=history, rare=efg.summarize(rows),
               strict=dict(count=len(strict), score=float(sum(1 - r['M'] / r['T'] for r in strict)),
                           score_fraction=float(sum(1 - r['M'] / r['T'] for r in strict) / max(1, len(rows))),
                           ratio_min=min((r['M'] / r['T'] for r in strict), default=None),
                           reach_max=max((r['reach'] for r in strict), default=None),
                           margin_over_units_median=float(np.median([r['M'] for r in strict]) / G.units)
                           if strict else None),
               leak=leak(rows, G.units), seconds=perf_counter() - t0)
    return out, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--games', nargs='+', default=list(BUDGET))
    args = parser.parse_args()
    report = {}
    for name in args.games:
        out, rows = census(name, BUDGET[name])
        report[name] = out
        print(json.dumps({k: v for k, v in out.items() if k != 'trace'}), flush=True)
    args.output.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
