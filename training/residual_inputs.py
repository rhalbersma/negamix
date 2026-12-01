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
import itertools
import json
from pathlib import Path

import numpy as np

from generic_leduc_games import load_game as _load_game
from generic_neural_tree import Node, compile_tree
from kuhn_ladder import NEXT, OWNERS
from pinned_root import root_rows, security_lp
import residual as R
from run_nested_negamix import stage_states

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')
PARAMETERIZED = ('kuhn13',)


def kuhn_n(n, weights=None):
    """Kuhn poker with n ranked cards (n = 3 is standard Kuhn): n private types per seat.

    weights: optional card weights; a deal (c0, c1) has probability proportional to
    w[c0] w[c1], which makes some private types rare.
    """
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    def descend(h, cards):
        show = 1. if cards[0] > cards[1] else -1.
        if h >= 4:
            return Node(-1, payoff=(show, 1., 2.*show, -1., 2.*show)[h-4])
        seat = int(OWNERS[h])
        rank = cards[seat]
        options = tuple((1., descend(c, cards)) for c in NEXT[h])
        return Node(seat, options, info=(h, rank), observation=h, channel=rank)

    deals = list(itertools.permutations(range(n), 2))
    mass = np.array([w[a]*w[b] for a, b in deals])
    mass /= mass.sum()
    mass[int(np.argmax(mass))] += 1. - mass.sum()
    root = Node(-2, tuple((float(m), descend(0, cards)) for m, cards in zip(mass, deals)))
    return compile_tree(root, np.eye(4), 1.)


RARE = dict(n=13, rank=0, weight=.022)      # hero holds the lowest card with probability ~0.002


def load_game(name):
    if name.startswith('kuhn') and name[4:].isdigit():
        return kuhn_n(int(name[4:]))
    if name == 'kuhn13rare':
        w = np.ones(RARE['n'])
        w[RARE['rank']] = RARE['weight']
        return kuhn_n(RARE['n'], w)
    return _load_game(name)


def parameterized(name):
    """CFR+-trained blueprints (16, 128, 1024 iterations; average and current) plus derived fixtures."""
    from root_decision import Stream
    game = load_game(name)
    star = security_lp(game, 0).value
    rows = root_rows(game, 0)
    width = game.data[-1]
    uniform = np.zeros((len(game.counts), width))
    for i, c in enumerate(game.counts):
        uniform[i, :c] = 1./c
    stream = Stream(game, uniform, 'cfr+')
    out, done = [], 0
    for T, stage in ((16, 'early'), (128, 'late'), (1024, 'frozen-final')):
        stream.run(T - done)
        done = T
        for kind, p in (('current', stream.current), ('average', stream.average)):
            out.append((dict(source='frozen', optimizer='cfr+', seed=0, stage=stage, kind=kind), p.copy()))
    table = R.worst_actions(game, star)
    nash = R.nash_profile(game)
    out.append((dict(source='nash', optimizer='-', seed=-1, stage='exact', kind='nash'), nash))
    bases = [(m, p) for m, p in out if m['stage'] in ('frozen-final', 'exact') and m['kind'] in ('average', 'nash')]
    for m, p in bases:
        for corruption in ('flip', 'leak'):
            q, k, a = R.corrupt(p, rows, table, corruption)
            out.append((dict(m, source=m['source']+'+'+corruption, row=int(k), action=int(a)), q))
    return game, star, out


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
    parser.add_argument('--games', nargs='*', default=list(GAMES + PARAMETERIZED))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.games:
        game, star, out = parameterized(name) if name in PARAMETERIZED else collect(name, args.inputs)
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
