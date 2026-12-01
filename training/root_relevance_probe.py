"""Root relevance of descendant regions for the pinned root-policy question.

SPDX-License-Identifier: BSL-1.0.

For the pinned game G_p of a blueprint root policy, and the seat's current
witness, measure at the cutoff frontier of a depth-d layout:

* which child regions lie on the opponent's best-response path (only those
  can lower u_p immediately);
* the accumulated max-backup margins that each region may consume without
  changing u_p (gap windows, with summed slack split);
* interacting errors: allocating each region its full individual margin
  (no split at shared sequences) and checking whether u_p would rise.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game
import negamix_nested as nn
from pinned_root import pin_game, root_rows
from run_nested_negamix import stage_states


def probe(game, p, depth):
    rows = root_rows(game, 0)
    pin = pin_game(game, 0, rows, p)
    g, q = pin.game, pin.lower(p)
    topo = nn.Topology.of(g)
    session = nn.Session(g, topo, depth)
    root = nn.close_region(g, topo, [0])
    lay = session.layout(root)
    if not lay.children:
        return None
    hero = 0
    msg = nn.root_message(g, topo, root, q, hero)
    terms = nn.explicit_map(g, topo, root, lay.nodes, lay.kinds, lay.live, q, hero)
    kids = [nn.collapsed_of(session, k, q, hero) for k in lay.children]
    gap = nn.child_messages(g, lay, msg, q, terms, kids, 'gap')
    x = nn.realization(q, g.seats, g.data[7], g.counts, g.data[-1], hero)
    total = terms.matrix @ x
    current = []
    for region, m in zip(lay.children, kids):
        v, _ = nn.local_values(g, region, hero, m.matrix @ x)
        e = np.zeros_like(v)
        e[nn.opponent_entries(g, region, hero)] = v[nn.opponent_entries(g, region, hero)]
        current.append(e)
        total = total + e
    pre = lay.live[g.seats[lay.live] != hero]
    order = np.sort(pre)[::-1].copy()

    def root_value(contribs):
        tot = terms.matrix @ x
        for c in contribs:
            tot = tot + c
        agg, _ = nn._aggregate(tot, np.zeros_like(tot), order, g.data[7], g.counts, g.data[-1])
        return float(agg[0])

    base = root_value(current)
    # Split (sound) windows plugged in.
    split = []
    for e, m in zip(current, gap):
        c = e.copy()
        c[m.opponents] = m.window
        split.append(c)
    # Unsplit: each holder at a shared sequence gets the whole slack.
    holders = {}
    for k, m in enumerate(gap):
        for s in m.opponents:
            holders.setdefault(int(s), []).append(k)
    unsplit = []
    for k, (e, m) in enumerate(zip(current, gap)):
        c = e.copy()
        for j, s in enumerate(m.opponents):
            n = len(holders[int(s)])
            c[s] = e[s] + n*(m.window[j] - e[s])
        unsplit.append(c)
    relevant = [bool(m.weight.max(initial=0.) > 0.) for m in gap]
    slack = [float(np.sum(m.window - e[m.opponents])) for e, m in zip(current, gap)]
    shared = sum(len(v) > 1 for v in holders.values())
    return dict(regions=len(lay.children), relevant=int(sum(relevant)),
                histories=int(sum(r.mask.sum() for r in lay.children)),
                relevant_histories=int(sum(r.mask.sum() for r, f in zip(lay.children, relevant) if f)),
                with_slack=int(sum(s > 1e-15 for s in slack)), u_p=base,
                split_root=root_value(split), unsplit_root=root_value(unsplit),
                shared_sequences=int(shared))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name in ('kuhn', 'leduc'):
        game = load_game(name)
        with gzip.open(args.inputs/f'{name}-raw.json.gz', 'rt') as s:
            runs = [r for r in json.load(s) if r['neural']]
        for run in runs:
            for stage, step, kind, p, _, _ in stage_states(game, name, run, args.inputs/f"{run['tag']}.npz",
                                                           True, False):
                for depth in (1, 2):
                    r = probe(game, p, depth)
                    if r is not None:
                        rows.append(dict(game=name, optimizer=run['optimizer'], seed=run['seed'],
                                         stage=stage, kind=kind, depth=depth, **r))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=1))
    for name in ('kuhn', 'leduc'):
        for depth in (1, 2):
            sel = [r for r in rows if r['game'] == name and r['depth'] == depth]
            if not sel:
                continue
            print(name, depth, 'regions', np.median([r['regions'] for r in sel]),
                  'relevant frac %.2f' % np.mean([r['relevant']/r['regions'] for r in sel]),
                  'relevant history frac %.2f' % np.mean([r['relevant_histories']/r['histories'] for r in sel]),
                  'split violations', sum(r['split_root'] > r['u_p'] + 1e-12 for r in sel),
                  'unsplit violations', sum(r['unsplit_root'] > r['u_p'] + 1e-12 for r in sel), '/', len(sel))


if __name__ == '__main__':
    main()
