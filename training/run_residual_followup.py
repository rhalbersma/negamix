"""Follow-up studies for safe residual refinement.

SPDX-License-Identifier: BSL-1.0.

study 'types'      rare-error repair with per-type certification (Kuhn-13 with a rare
                   private type, plus uniform Kuhn-13 controls): actual global loss, the
                   rare row's blunder mass, its exact marginal loss, certified per-type
                   bound, collateral movement of unrelated types, and the work split.
study 'tolerance'  certification requirements as a function of the permitted risk eps.
study 'traces'     per-decision online features, operations, costs and forked operation
                   slates with oracle labels kept separate, for future control/risk heads.

All exact losses come from the independent LP oracle and are never fed back online.
"""

import argparse
import copy
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pinned_root import root_rows, security_lp
import residual as R
from residual_inputs import RARE, load_game

FULL = {'G': .4, 'P': .3, 'B': .3}
TYPE_METHODS = [
    ('cfr+/raw', 'cfr+', 'raw', 0., None, {}),
    ('dcfr/raw', 'dcfr', 'raw', 0., None, {}),
    ('mmd-moving/raw', 'mmd-moving', 'raw', 0., None, {}),
    ('cfr+/strict', 'cfr+', 'strict', 0., {'G': .5, 'P': .5}, {}),
    ('full/strict', 'cfr+', 'strict', 0., FULL, {}),
    ('bundle/absolute@1e-05', 'none', 'absolute', 1e-5, {'B': 1.}, {}),
    ('bundle/absolute@1e-05+types@1e-06', 'none', 'absolute', 1e-5, {'B': 1.}, dict(type_tol=1e-6)),
    ('full/union@1e-05', 'cfr+', 'union', 1e-5, FULL, {}),
    ('full/union@1e-05+types@1e-06', 'cfr+', 'union', 1e-5, FULL, dict(type_tol=1e-6)),
    ('full/union@1e-05+types@0', 'cfr+', 'union', 1e-5, FULL, dict(type_tol=0.)),
]
EPS = (0., 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
TOL_METHODS = [('full/union', 'cfr+', 'union', FULL), ('full/anchored', 'cfr+', 'anchored', FULL),
               ('bundle/absolute', 'none', 'absolute', {'B': 1.}), ('cfr+/union', 'cfr+', 'union', {'G': .5, 'P': .5})]
BUDGET = {'kuhn': 1e6, 'leduc': 1e7, 'kuhn13': 3e6, 'kuhn13rare': 3e6}


def type_fixtures():
    """Rare-type fixtures: the rare row's costliest pure action injected into strong starts."""
    from root_decision import Stream
    out = []
    for name in ('kuhn13rare', 'kuhn13'):
        game = load_game(name)
        rows = root_rows(game, 0)
        nash = R.nash_profile(game)
        k = RARE['rank'] if name == 'kuhn13rare' else 0
        r = rows[k]
        uniform = np.zeros_like(nash)
        for i, c in enumerate(game.counts):
            uniform[i, :c] = 1./c
        stream = Stream(game, uniform, 'cfr+')
        bases = [('nash', nash)]
        done = 0
        for T in (128, 1024):
            stream.run(T - done)
            done = T
            bases.append((f'cfr+{T}', stream.average.copy()))
        star = security_lp(game, 0).value
        for base, p in bases:
            # Costliest pure action of the rare row with the other rows of this base kept.
            worst = max(range(game.counts[r]), key=lambda a: R.phi(game, rows, _pure(p, r, a)) - star)
            for kind, mass in (('flip', 1.), ('leak', .25)):
                q = p.copy()
                e = np.zeros_like(q[r])
                e[worst] = 1.
                q[r] = (1.-mass)*q[r] + mass*e
                out.append((name, dict(base=base, corruption=kind, row=k, action=int(worst)), q))
    return out


def _pure(p, r, a):
    q = p.copy()
    q[r] = 0.
    q[r, a] = 1.
    return q


def study_types(output):
    with gzip.open(output, 'wt') as stream:
        for name, meta, bp in type_fixtures():
            game = load_game(name)
            star = security_lp(game, 0).value
            rows = root_rows(game, 0)
            k, a = meta['row'], meta['action']
            others = [s for j, s in enumerate(rows) if j != k]
            cache = {}

            def exact(root):
                key = root.tobytes()
                if key not in cache:
                    q = bp.copy()
                    q[rows] = root
                    full = R.phi(game, rows, q)
                    cache[key] = (full - star, full - R.phi(game, others, q))
                return cache[key]

            for mname, gen, rule, eps, weights, kw in TYPE_METHODS:
                t0 = perf_counter()
                res = R.run(game, bp, gen, rule, BUDGET[name], eps=eps, weights=weights, **kw)
                pts = []
                for p in res.points:
                    d, m = exact(p.deployed)
                    shift = max(float(np.abs(p.deployed[j] - bp[r]).sum()) for j, r in enumerate(rows) if j != k)
                    pts.append([p.work, d, m, float(p.deployed[k, a]), shift, p.upper,
                                None if p.type_upper is None else p.type_upper[k]])
                stream.write(json.dumps(dict(game=name, **meta, method=mname, prior=float(res.prior[k]),
                                             blueprint=list(exact(bp[rows])), points=pts,
                                             work_split={b: int(v) for b, v in res.work.items() if v},
                                             seconds=perf_counter()-t0)) + '\n')
                stream.flush()
            print('types', name, meta, flush=True)


def study_tolerance(game_name, inputs, output, select, shard='0/1', skip=0):
    game = load_game(game_name)
    star = security_lp(game, 0).value
    rows = root_rows(game, 0)
    profiles = np.load(inputs/f'{game_name}.npz')['profiles']
    meta = json.loads((inputs/f'{game_name}.json').read_text())
    k, n = map(int, shard.split('/'))
    idx = [j for j, m in enumerate(meta) if select(m)][skip:][k::n]
    with gzip.open(output, 'wt') as stream:
        for j in idx:
            bp, m = profiles[j], meta[j]
            cache = {}

            def delta(root):
                key = root.tobytes()
                if key not in cache:
                    q = bp.copy()
                    q[rows] = root
                    cache[key] = R.phi(game, rows, q) - star
                return cache[key]

            base = delta(bp[rows])
            for mname, gen, rule, weights in TOL_METHODS:
                for eps in EPS:
                    t0 = perf_counter()
                    res = R.run(game, bp, gen, rule, BUDGET[game_name], eps=eps, weights=weights)
                    pts = [[p.work, delta(p.deployed), p.upper, p.kind] for p in res.points]
                    stream.write(json.dumps(dict(m, method=mname, epsilon=eps, blueprint_delta=base, points=pts,
                                                 work_split={b: int(v) for b, v in res.work.items() if v},
                                                 anchors=res.anchors, seconds=perf_counter()-t0)) + '\n')
                    stream.flush()
            print('tolerance', game_name, j, flush=True)


def study_allowance(output, inputs):
    """Proposition D1 on frozen and corrupted blueprints of Kuhn, Leduc and Kuhn-13."""
    import residual_allowance as A
    with open(output, 'w') as stream:
        rows = []
        for name in ('kuhn', 'leduc', 'kuhn13'):
            game = load_game(name)
            profiles = np.load(inputs/f'{name}.npz')['profiles']
            meta = json.loads((inputs/f'{name}.json').read_text())
            pick = [j for j, m in enumerate(meta) if m['source'] != 'frozen' or m['kind'] == 'average'][::2]
            for j in pick:
                for mode, levels in (('gap', 1), ('gap', 2), ('targeted', 1), ('unsplit', 1)):
                    for s in (0., 1e-5, 1e-4, 1e-3):
                        r = A.probe(game, profiles[j], s, levels, samples=8, mode=mode, seed=j)
                        rows.append(dict(meta[j], game=name, **r))
            print('allowance', name, flush=True)
        stream.write(json.dumps(rows))


def fork(res, op, chunk):
    """Apply one operation to a deep copy of the controller; the game tree is shared."""
    memo = {id(res.game): res.game, id(res.blueprint): res.blueprint}
    c = copy.deepcopy(res, memo)
    c.trace = None
    before = c.total()
    c.apply(op, chunk)
    return c, c.total() - before


def study_traces(game_name, inputs, output, select, forks=8):
    """Trajectories of the union controller with forked operation slates at log-spaced decisions."""
    game = load_game(game_name)
    star = security_lp(game, 0).value
    rows = root_rows(game, 0)
    profiles = np.load(inputs/f'{game_name}.npz')['profiles']
    meta = json.loads((inputs/f'{game_name}.json').read_text())
    budget = BUDGET[game_name]
    with gzip.open(output, 'wt') as stream:
        for j in [j for j, m in enumerate(meta) if select(m)]:
            bp, m = profiles[j], meta[j]
            cache = {}

            def delta(root):
                key = np.asarray(root).tobytes()
                if key not in cache:
                    q = bp.copy()
                    q[rows] = np.asarray(root)
                    cache[key] = R.phi(game, rows, q) - star
                return cache[key]

            for eps in (1e-6, 1e-4):
                gen = R.generator(game, bp, 'cfr+')
                res = R.Residual(game, bp, gen, 'union', eps, FULL, trace=True)
                marks = set(np.unique(np.geomspace(1, 60, forks).astype(int)).tolist())
                size, step, records = 1., 0, []
                while res.total() < budget:
                    slate = []
                    if step in marks:
                        for op in ('G', 'P', 'B'):
                            if not res.available(op):
                                continue
                            for mult in (1, 4):
                                c, cost = fork(res, op, max(1, int(size*mult)))
                                slate.append(dict(op=op, chunk=int(size*mult), cost=int(cost),
                                                  features=c.snapshot(),
                                                  oracle=dict(deployed=delta(c.deployed), candidate=delta(c.candidate),
                                                              anchor=delta(c.anchor))))
                    pre = dict(features=res.snapshot(),
                               oracle=dict(deployed=delta(res.deployed), anchor=delta(res.anchor),
                                           candidate=delta(res.candidate)))
                    if not res.step(max(1, int(size))):
                        break
                    rec = res.trace[-1]
                    roots = rec.pop('roots')
                    rec['oracle'] = {k: delta(v) for k, v in roots.items()}
                    rec['state'] = pre
                    rec['slate'] = slate
                    rec['step'] = step
                    records.append(rec)
                    size *= 1.25
                    step += 1
                stream.write(json.dumps(dict(m, schema='negamix-residual-trace/1', epsilon=eps, rule='union',
                                             weights=FULL, generator='cfr+', star=star,
                                             blueprint_delta=delta(bp[rows]), records=records)) + '\n')
                stream.flush()
            print('traces', game_name, j, flush=True)


SELECT = {
    'tolerance': lambda m: (m['source'] != 'frozen') or m['stage'] in ('late', 'frozen-final') and m['kind'] == 'average',
    'traces': lambda m: (m['source'] in ('nash+flip', 'nash+leak', 'frozen+flip', 'frozen+leak') and m.get('seed', 0) in (0, -1))
    or (m['source'] == 'frozen' and m['seed'] == 0 and m['kind'] == 'average'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('types', 'tolerance', 'traces', 'allowance'))
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', default='kuhn')
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--skip', type=int, default=0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.study == 'allowance':
        study_allowance(args.output, args.inputs)
    elif args.study == 'types':
        study_types(args.output)
    elif args.study == 'tolerance':
        study_tolerance(args.game, args.inputs, args.output, SELECT['tolerance'], args.shard, args.skip)
    else:
        study_traces(args.game, args.inputs, args.output, SELECT['traces'])


if __name__ == '__main__':
    main()
