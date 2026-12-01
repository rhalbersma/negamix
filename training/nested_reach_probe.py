"""Reach dependence of child certificates (Case B). SPDX-License-Identifier: BSL-1.0.

For each child region of a nested layout, a candidate child policy is
certified at the incumbent's incoming reach. The probe then perturbs the
incoming reach and records whether the same replacement is still valid
exactly, whether a cheap conservative test certifies it, and whether uniform
rescaling preserves it. The conservative test combines the basis envelope
(an upper bound on the candidate) with fixed opponent replies cached at the
original reach (a lower bound on the incumbent).
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_cfr import features, readout
from generic_neural_tree import policy
import negamix_nested as nn
from nested_fixtures import random_game


def local(game, region, hero, matrix, r, entries, choices=None):
    x = np.zeros(matrix.shape[1])
    x[entries] = r
    b = matrix @ x
    infos = nn.opponent_infos(game, region, hero)
    if choices is None:
        v, _ = nn.local_values(game, region, hero, b)
        return v
    parents, width = game.data[7], game.data[-1]
    v = b.copy()
    for i in infos:
        j, a = parents[i]
        v[0 if j < 0 else 1+j*width+a] += v[1+i*width+choices[i]]
    return v


def replies(game, region, hero, matrix, r, entries):
    x = np.zeros(matrix.shape[1])
    x[entries] = r
    v = matrix @ x
    parents, counts, width = game.data[7], game.counts, game.data[-1]
    choice = {}
    for i in nn.opponent_infos(game, region, hero):
        base = 1+i*width
        choice[i] = int(np.argmax(v[base:base+counts[i]]))
        j, a = parents[i]
        v[0 if j < 0 else 1+j*width+a] += v[base+choice[i]]
    return choice


def probe(game, p, depth, rng, trials):
    topo = nn.Topology.of(game)
    session = nn.Session(game, topo, depth)
    root = nn.close_region(game, topo, [0])
    rows = []
    stack = [root]
    while stack:
        region = stack.pop()
        lay = session.layout(region)
        stack.extend(lay.children)
        if region is root:
            continue
        for hero in (0, 1):
            edit = nn.hero_rows(game, region, hero)
            entries = nn.entry_sequences(game, region, hero)
            if not len(edit) or len(entries) < 2:
                continue
            x = nn.realization(p, game.seats, game.data[7], game.counts, game.data[-1], hero)
            r = x[entries]
            if r.sum() <= 0.:
                continue
            inc = nn.collapsed_of(session, region, p, hero).matrix
            opp = nn.opponent_entries(game, region, hero)
            for _ in range(trials):
                cand = p.copy()
                noise = policy(rng.random(p.shape), game.counts)
                cand[edit] = .7*p[edit] + .3*noise[edit]
                new = nn.collapse(game, topo, region, nn.explicit_map(
                    game, topo, region, *nn.full_region_nodes(game, region), edit, cand, hero), cand).matrix
                e_inc = local(game, region, hero, inc, r, entries)[opp]
                e_new = local(game, region, hero, new, r, entries)[opp]
                if np.any(e_new > e_inc + 1e-13):
                    continue                      # not certified at the issued reach
                cached = replies(game, region, hero, inc, r, entries)
                basis = np.array([local(game, region, hero, new, np.eye(len(entries))[k], entries)[opp]
                                  for k in range(len(entries))])
                for scale in (False, True):
                    r2 = r*rng.uniform(.25, 4.) if scale else r*rng.uniform(.25, 4., size=len(r))
                    t = perf_counter()
                    exact = bool(np.all(local(game, region, hero, new, r2, entries)[opp]
                                        <= local(game, region, hero, inc, r2, entries)[opp] + 1e-13))
                    exact_s = perf_counter()-t
                    t = perf_counter()
                    upper = r2 @ basis
                    lower = local(game, region, hero, inc, r2, entries, cached)[opp]
                    cheap = bool(np.all(upper <= lower + 1e-13))
                    cheap_s = perf_counter()-t
                    rows.append(dict(depth=depth, hero=hero, entries=len(entries), opponents=len(opp),
                                     uniform=scale, exact=exact, cheap=cheap,
                                     false_accept=cheap and not exact,
                                     exact_seconds=exact_s, cheap_seconds=cheap_s))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    out = []
    for seed in range(20):
        g = random_game(seed, hidden=.4, depth=4)
        p = policy(rng.random((len(g.counts), g.data[-1])), g.counts)
        out += [dict(r, game=f'random{seed}') for r in probe(g, p, 1, rng, 4)]
    game = load_game('leduc')
    w, b, f, inv, _ = features(game.observations, 0)
    with np.load(args.inputs/'leduc-cfr+-neural-s0.npz') as cp:
        for kind in ('average', 'regret'):
            p = readout(game, cp[kind], f, True, 2e-13)
            for depth in (1, 2):
                out += [dict(r, game='leduc', kind=kind) for r in probe(game, p, depth, rng, 12)]
    summary = {}
    for key in ('random', 'leduc'):
        for uniform in (False, True):
            sel = [r for r in out if r['game'].startswith(key) and r['uniform'] == uniform]
            if not sel:
                continue
            summary[f'{key}-{"uniform" if uniform else "general"}'] = dict(
                cases=len(sel), exact_valid=float(np.mean([r['exact'] for r in sel])),
                cheap_certified=float(np.mean([r['cheap'] for r in sel])),
                false_accepts=int(sum(r['false_accept'] for r in sel)),
                cheap_of_valid=float(np.mean([r['cheap'] for r in sel if r['exact']]))
                if any(r['exact'] for r in sel) else None,
                median_exact_us=1e6*float(np.median([r['exact_seconds'] for r in sel])),
                median_cheap_us=1e6*float(np.median([r['cheap_seconds'] for r in sel])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, cases=out), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
