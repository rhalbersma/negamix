# SPDX-License-Identifier: BSL-1.0
"""S9b diagnostic for finding 2: which average-accumulation convention reproduces c5_proc A's printed averages?

The engine (four_quadrant_cfr.procedural_round + cfr_optimizer.apply_seat) is run unchanged; its current iterates
already agree with C5's printed ones. Alongside it, this script keeps candidate averages built from the same iterate
sequence (never fed back), and scores R - V_R* of each candidate at T = 10 / 100 / 1000 against the printed values.
No C5 code is read or run: the candidates are generic conventions.

Candidates: iterate x weight x seat-1 clock:
* iterate 'pre'  : the seat's policy before its own update in round t (the engine's convention);
  iterate 'post' : the seat's policy after its own update in round t;
* weight w(t) = t^gamma with gamma = the schedule's (cfr+ 1, pdcfr+ 5; the engine's), 0 (uniform), 1, 2;
* seat-1 clock c: seat 1 weights w(t + c), c in {0, -1, +1}; seat 0 always w(t).
The average is realization-weighted (policy times own reach under the same iterate), as in the engine.
Writes results/s9/s9b/averaging.json.
"""

import itertools
import json
from pathlib import Path

import numpy as np

from cfr_optimizer import SCHEDULES
from four_quadrant_cfr import procedural_round
from s9_augmented import AugmentedGame, AugmentedRules, initial, normalized
from s9b_parity import Instance

OUT = Path(__file__).resolve().parent.parent / 'results' / 's9' / 's9b' / 'averaging.json'

# c5_proc_out.txt A, printed average R - V_R* (T = 10 / 100 / 1000; KP13 10 / 100)
C5 = {
    ('RPS*', 0, .3, 'complete', 'cfr+'): (1.5e-02, 1.5e-03, 1.2e-04),
    ('RPS*', 0, .3, 'complete', 'pdcfr+'): (8.7e-03, 3.1e-08, 3.2e-14),
    ('KP3', 0, .03, 'complete', 'cfr+'): (3.6e-02, 1.4e-03, 2.4e-04),
    ('KP3', 0, .03, 'complete', 'pdcfr+'): (1.6e-02, 4.1e-04, 1.8e-05),
    ('KP3', 0, .3, 'complete', 'cfr+'): (2.2e-02, 4.2e-04, 3.9e-06),
    ('KP3', 0, .3, 'complete', 'pdcfr+'): (2.7e-02, 3.7e-05, 2.4e-06),
    ('KP3', 1, .03, '{bp}', 'cfr+'): (1.2e-02, 1.4e-04, 1.6e-06),
    ('KP3', 1, .03, '{bp}', 'pdcfr+'): (6.7e-04, 4.9e-06, 6.3e-10),
    ('KP3', 1, .03, 'complete', 'cfr+'): (3.4e-02, 1.0e-03, 5.2e-05),
    ('KP3', 1, .03, 'complete', 'pdcfr+'): (3.5e-02, 6.3e-08, 6.5e-14),
    ('KP13', 1, .3, 'complete', 'cfr+'): (1.4e-02, 1.7e-04),
    ('KP13', 1, .3, 'complete', 'pdcfr+'): (1.8e-02, 9.5e-08),
}
GAME = {'RPS*': 'perturbed', 'KP3': 'kuhn', 'KP13': 'kuhn13'}
CANDIDATES = [dict(iterate=it, gamma=g, clock=c, reach='own') for it, g, c in
              itertools.product(('pre', 'post'), ('schedule', 0, 1, 2), (0, -1, 1))]
# Reach-weighted variants: weight each infoset by the summed full reach (chance x both players) of its histories,
# taken in the seat's own traversal of the alternating round (seat 1's traversal sees seat 0's updated policy).
CANDIDATES += [dict(iterate='pre', gamma=g, clock=0, reach=r) for g in ('schedule', 0, 1)
               for r in ('full-own-traversal', 'full-round-start')]
# Unweighted behavioural averages, and iterate/reach mismatches (pre policy with post reach and vice versa).
CANDIDATES += [dict(iterate=it, gamma=g, clock=0, reach=r) for it in ('pre', 'post') for g in ('schedule', 0, 1)
               for r in ('none', 'own-pre', 'own-post')]


def own_reach(game, p):
    reach = np.ones(len(game.counts))
    for i, (j, a) in enumerate(game.parent_seq):
        if j >= 0:
            reach[i] = reach[j] * p[j, a]
    return reach


def full_reach(game, p):
    """Per row: sum over the infoset's histories of chance x reach_0 x reach_1 under policy p."""
    out = np.zeros(len(game.counts))
    game.counting = False

    def visit(ctx, r0, r1):
        actor = ctx.state.actor
        if actor == -1:
            return
        if actor >= 0:
            i = game.info(ctx)
            out[i] += ctx.chance * r0 * r1
        for a, child in enumerate(game.children(ctx)):
            if actor == 0:
                visit(child, r0 * p[i, a], r1)
            elif actor == 1:
                visit(child, r0, r1 * p[i, a])
            else:
                visit(child, r0, r1)
    visit(game.root, 1., 1.)
    game.counting = True
    return out


def matches(ours, target):
    """Agreement at the printed precision (two significant digits): |ours - target| <= 0.05 * 10^floor(log10)."""
    if target == 0.:
        return abs(ours) < 1e-15
    if target < 1e-12:                       # printed values at round-off level: same order of magnitude
        return 0 < ours < 1e-12
    return abs(ours - target) <= .051 * 10 ** np.floor(np.log10(abs(target)))


def run_case(key, T):
    label, s, eps, which, algo = key
    inst = Instance(label, GAME[label], s, eps)
    V_R, _ = inst.V_R(which)
    rules = AugmentedRules(inst.F, s, inst.portfolio, inst.witnesses(which))
    game = AugmentedGame(rules)
    state = initial(game)
    sch = SCHEDULES[algo]
    seats = np.asarray(game.seats)
    acc = [np.zeros_like(state[0]) for _ in CANDIDATES]
    out = {k: [] for k in range(len(CANDIDATES))}
    engine = []
    for t in range(1, max(T) + 1):
        before = state[0].copy()
        procedural_round(game, state, sch, t)
        after = state[0]
        mixed = np.where((seats == 0)[:, None], after, before)      # seat 1's traversal: seat 0 already updated
        reach = {'own-pre': own_reach(game, before), 'own-post': own_reach(game, after),
                 'none': np.ones(len(game.counts))}
        if any(c['reach'] != 'own' for c in CANDIDATES):
            start, own_trav = full_reach(game, before), full_reach(game, mixed)
            reach['full-round-start'] = start
            reach['full-own-traversal'] = np.where(seats == 0, start, own_trav)
        for n, cand in enumerate(CANDIDATES):
            p = before if cand['iterate'] == 'pre' else after
            gamma = sch.gamma if cand['gamma'] == 'schedule' else cand['gamma']
            w = np.where(seats == 0, float(t) ** gamma, max(t + cand['clock'], 0) ** gamma)
            rw = reach[f"own-{cand['iterate']}"] if cand['reach'] == 'own' else reach[cand['reach']]
            acc[n] += w[:, None] * p * rw[:, None]
        if t in T:
            for n in range(len(CANDIDATES)):
                out[n].append(game.best_responses(normalized(acc[n], game.counts))[1 - s] - V_R)
            engine.append(game.best_responses(normalized(state[2], game.counts))[1 - s] - V_R)
    return out, engine


def main():
    results = []
    for key, target in C5.items():
        T = (10, 100, 1000)[:len(target)]
        out, engine = run_case(key, T)
        rec = dict(case=' '.join(map(str, key)), c5=list(target), engine=engine, candidates=[])
        for n, cand in enumerate(CANDIDATES):
            rec['candidates'].append(dict(cand, values=out[n], match=all(matches(v, c) for v, c in zip(out[n], target))))
        results.append(rec)
        print(rec['case'], 'engine', ['%.1e' % v for v in engine], 'c5', target,
              'matching:', [f"{c['iterate']}/{c['gamma']}/{c['clock']:+d}/{c['reach']}" for c in rec['candidates'] if c['match']])
    summary = []
    for n, cand in enumerate(CANDIDATES):
        hits = [r['case'] for r in results if r['candidates'][n]['match']]
        summary.append(dict(cand, matched=len(hits), of=len(results)))
    summary.sort(key=lambda d: -d['matched'])
    print('best:', summary[:6])
    OUT.write_text(json.dumps(dict(description=__doc__, cases=results, summary=summary), indent=1) + '\n')


if __name__ == '__main__':
    main()
