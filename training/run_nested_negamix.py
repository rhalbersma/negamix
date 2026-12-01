"""Frozen-network experiments for compositional nested search. SPDX-License-Identifier: BSL-1.0.

All search runs use frozen PR #29 readouts. Every deployed policy is scored by
independent exact two-seat best responses, separately timed. Training-equivalent
compute uses continuations measured on the same host.
"""

import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_negamix import cached_profile, certify, prefix, proposal, response_map
from generic_neural_cfr import advance, features, initial, readout
from generic_neural_tree import best_responses
from negamix_followup import continuation
import negamix_nested as nn
from run_generic_negamix import assumptions

GUARD = 2e-13
BUDGETS = (1, 4, 16, 64)


def score(p, game):
    return max(0., float(best_responses(p, game.data).sum())*.5e6)


def stage_states(game, name, run, path, stages, followups=True):
    """Frozen readouts at the PR #30 stages plus same-host training continuations."""
    algo, seed = run['optimizer'], run['seed']
    discounted = algo == 'dcfr'
    w, b, f, inverse, _ = features(game.observations, seed)
    with np.load(path, allow_pickle=False) as cp:
        heads = (cp['regret'].copy(), cp['average'].copy())
        np.testing.assert_array_equal(cp['w'], w)
        end = int(cp['step'])
    regular = [r['step'] for r in run['records']]
    marks = [(tag, min(regular[1:], key=lambda t: abs(t-end*ratio)))
             for tag, ratio in (('early', .004), ('intermediate', .08), ('late', .65))] if stages else []
    random_start = name in GAMES_ORDER[:3]
    state = initial(game, True, f, inverse, seed, random_start)
    tab = initial(game, False, f, inverse, seed, random_start)
    start = 0
    for stage, t in [*marks, ('frozen-final', end)]:
        if stage == 'frozen-final':
            if stages:
                tab = advance(*tab, game.data, game.groups, f, inverse, False, start, t, discounted,
                              1.5, .5, 2 if discounted else 1, seed, 0, 0., GUARD)[:2]
            state = heads
        elif t > start:
            state = advance(*state, game.data, game.groups, f, inverse, True, start, t, discounted,
                            1.5, .5, 2 if discounted else 1, seed, 0, 0., GUARD)[:2]
            tab = advance(*tab, game.data, game.groups, f, inverse, False, start, t, discounted,
                          1.5, .5, 2 if discounted else 1, seed, 0, 0., GUARD)[:2]
        start = t
        follow = None
        if stages and followups:
            follow = dict(neural=continuation(game, state, f, inverse, seed, algo, t, True, GUARD),
                          tabular=continuation(game, tab, f, inverse, seed, algo, t, False, GUARD))
        for index, kind in enumerate(('current', 'average')):
            began = perf_counter()
            p = readout(game, state[index], f, True, GUARD)
            neural = perf_counter()-began
            target = next(r[f'{kind}_micro'] for r in run['records'] if r['step'] == t)
            np.testing.assert_allclose(score(p, game), target, rtol=0., atol=2e-6)
            yield stage, t, kind, p, neural, follow


def crossing(follow, kind, target):
    """First same-host training passage at or below target; None if censored at 2,048 updates."""
    if follow is None:
        return None
    out = {}
    for arm in ('neural', 'tabular'):
        rec = follow[arm]
        hit = next((r for r in rec if r[f'{kind}_micro'] <= target + 2e-6), None)
        out[arm] = dict(censored=hit is None,
                        updates=None if hit is None else hit['step']-rec[0]['step'],
                        seconds=None if hit is None else hit['train_seconds'],
                        horizon_updates=rec[-1]['step']-rec[0]['step'],
                        horizon_seconds=rec[-1]['train_seconds'])
    return out


def root_search(game, p, depth, budget, algo):
    """PR #30 certified root replacement, timed on this host."""
    t0 = perf_counter()
    full = prefix(game, None, fast=True)
    fixed = cached_profile(game, p, full)
    layout = full if depth is None else prefix(game, depth, fast=True)
    models = [response_map(game, layout, p, h, fast=True) for h in (0, 1)]
    setup = perf_counter()-t0
    t1 = perf_counter()
    _, average, traversals = proposal(game, layout, p, fixed, budget, algo, True)
    t2 = perf_counter()
    deployed = p.copy()
    calls = 0
    for h in (0, 1):
        sel, _, c, _, _ = certify(game, models[h], p, average, intersect=True)
        deployed[models[h].rows] = sel[models[h].rows]
        calls += c
    t3 = perf_counter()
    n = len(game.data[1])
    nnz = sum(m.payoff.nnz + len(m.payoff.indptr) for m in models)
    visits = dict(setup=3*n, optimize=int(traversals)*len(layout.nodes), certify=calls*nnz//2)
    return deployed, dict(visits=visits, setup_seconds=setup, optimize_seconds=t2-t1, certify_seconds=t3-t2,
                          online_seconds=t3-t1, total_seconds=t3-t0, traversals=int(traversals),
                          support_passes=calls, layout_depth=int(layout.depth),
                          map_nonzeros=[int(m.payoff.nnz) for m in models])


def nested_run(game, p, **kw):
    t0 = perf_counter()
    topo = nn.Topology.of(game)
    session = nn.Session(game, topo, kw.get('depth') or 1, kw.pop('transfer', 'restart'),
                         kw.pop('gamma', .5), kw.pop('scout', False))
    trace_rows = []
    began = [perf_counter()]
    base = best_responses(p, game.data)

    def trace(sweep, q, s):
        elapsed = perf_counter()-t0
        t = perf_counter()
        br = best_responses(q, game.data)
        trace_rows.append(dict(sweep=sweep, micro=max(0., float(br.sum()))*.5e6,
                               visits=sum(s.stats.visits().values()),
                               cumulative_seconds=elapsed-sum(r['eval_seconds'] for r in trace_rows),
                               eval_seconds=perf_counter()-t))
    out, session = nn.run_nested(game, p, session=session, trace=trace, **kw)
    total = perf_counter()-t0-sum(r['eval_seconds'] for r in trace_rows)
    after = best_responses(out, game.data)
    s = session.stats
    return out, dict(total_seconds=total, phase_seconds=s.seconds, regions=s.regions,
                     prefix_histories=s.prefix_histories, explicit_map_histories=s.explicit_map_histories,
                     traversals=s.traversals, evaluations=s.evaluations, accepted=s.accepted,
                     rejected=s.rejected, scout=[s.scout_accept, s.scout_reject, s.scout_inconclusive],
                     collapsed=s.collapsed, collapsed_cache_hits=s.collapsed_cache_hits,
                     map_nonzeros=s.map_nonzeros, sweeps=trace_rows, visits=s.visits(),
                     ledger=s.ledger, reductions=s.reductions, researches=s.researches,
                     br_increase=float(np.max(after-base)))


def blueprint_experiment(game, name, p, meta, follow, stream, quick=False):
    base = score(p, game)
    poker = name in ('kuhn', 'leduc')
    depths = (1, 2, 4) if name == 'leduc' else ((1, 2) if poker else (1,))
    algo = meta['optimizer']

    def emit(method, deployed, info, **extra):
        t = perf_counter()
        after = score(deployed, game)
        br = best_responses(deployed, game.data)
        row = dict(meta, method=method, baseline_micro=base, deployed_micro=after,
                   br_after=br.tolist(), eval_seconds=perf_counter()-t, **extra, **info)
        if method != 'nested-raw':
            assert after <= base + 2e-6, (name, method, extra, base, after)
            if meta['stage'].startswith('nash'):
                assert after < 2e-6
        row['training'] = crossing(follow, meta['kind'], after)
        stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
        return after

    for depth in (*depths, None):
        for budget in BUDGETS if not quick else (4, 16):
            deployed, info = root_search(game, p, depth, budget, algo)
            emit('root', deployed, info, depth=depth, budget=budget)
    for depth in depths:
        for budget in BUDGETS if not quick else (4, 16):
            for mode in ('tight', 'gap'):
                for order in ('bottom-up', 'top-down'):
                    deployed, info = nested_run(game, p, depth=depth, budget=budget, optimizer=algo,
                                                mode=mode, order=order)
                    emit('nested', deployed, info, depth=depth, budget=budget, mode=mode, order=order)
        deployed, info = nested_run(game, p, depth=depth, budget=16, optimizer=algo, mode='gap',
                                    certify=False)
        emit('nested-raw', deployed, info, depth=depth, budget=16, mode='none', order='bottom-up')
        for budget in (4, 16):
            deployed, info = nested_run(game, p, depth=depth, budget=budget, optimizer=algo,
                                        mode='gap', scout=True)
            emit('nested-scout', deployed, info, depth=depth, budget=budget, mode='gap',
                 order='bottom-up')
        for transfer in ('restart', 'keep', 'discount'):
            deployed, info = nested_run(game, p, depth=depth, budget=4, optimizer=algo, mode='gap',
                                        sweeps=16, transfer=transfer)
            emit('persistent', deployed, info, depth=depth, budget=4, mode='gap', order='bottom-up',
                 transfer=transfer, sweeps_run=16)
    if poker:
        schedule = list(depths) + [None]
        for transfer in ('restart', 'keep'):
            deployed, info = nested_run(game, p, depth=1, budget=16, optimizer=algo, mode='gap',
                                        schedule=schedule, transfer=transfer)
            emit('deepening', deployed, info, depth=None, budget=16, mode='gap', order='bottom-up',
                 transfer=transfer, schedule=[d if d is not None else -1 for d in schedule])
        deployed, info = nested_run(game, p, depth=None, budget=16*len(schedule), optimizer=algo,
                                    mode='gap')
        emit('deepening-direct', deployed, info, depth=None, budget=16*len(schedule), mode='gap',
             order='bottom-up')
        rng = np.random.default_rng(meta['seed'])
        leaves = np.flatnonzero(game.data[1] == -1)
        for sample in rng.choice(leaves, size=3, replace=False):
            for depth in depths[:2]:
                topo = nn.Topology.of(game)
                session = nn.Session(game, topo, depth)
                t0 = perf_counter()
                nn.run_nested(game, p, depth, 16, algo, True, 'gap', 'top-down', session=session,
                              focus=int(sample), certify=True)
                cold = perf_counter()-t0
                regions = session.stats.regions
                t1 = perf_counter()
                deployed, _ = nn.run_nested(game, p, depth, 16, algo, True, 'gap', 'top-down',
                                            session=session, focus=int(sample))
                warm = perf_counter()-t1
                emit('trajectory', deployed, dict(cold_seconds=cold, warm_seconds=warm,
                                                  regions_on_path=regions,
                                                  per_region_seconds=warm/max(1, regions)),
                     depth=depth, budget=16, mode='gap', order='top-down', leaf=int(sample))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--game', choices=GAMES_ORDER, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42, 43])
    parser.add_argument('--no-stages', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    game = load_game(args.game)
    warm = nn.run_nested(game, nn.policy(np.ones((len(game.counts), game.data[-1])), game.counts), 1, 2)
    started = perf_counter()
    with gzip.open(args.output/f'{args.game}-nested.jsonl.gz', 'wt') as stream:
        for tag, p in assumptions(game, args.game):
            for algo in ('cfr+', 'dcfr'):
                meta = dict(game=args.game, optimizer=algo, seed=0, stage=tag, step=0, kind='average')
                blueprint_experiment(game, args.game, p, meta, None, stream, args.quick)
        with gzip.open(args.inputs/f'{args.game}-raw.json.gz', 'rt') as s:
            runs = json.load(s)
        for run in runs:
            if not run['neural'] or run['seed'] not in args.seeds:
                continue
            path = args.inputs/f"{run['tag']}.npz"
            for stage, step, kind, p, neural, follow in stage_states(game, args.game, run, path,
                                                                     not args.no_stages):
                meta = dict(game=args.game, optimizer=run['optimizer'], seed=run['seed'], stage=stage,
                            step=step, kind=kind, direct_neural_seconds=neural)
                blueprint_experiment(game, args.game, p, meta, follow, stream, args.quick)
                if follow is not None and kind == 'average':
                    stream.write(json.dumps(dict(meta, method='followup', records=follow),
                                            separators=(',', ':'))+'\n')
            print(run['tag'], round(perf_counter()-started, 1), flush=True)
    with open(args.output/f'{args.game}-meta.json', 'w') as s:
        json.dump(dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       seconds=perf_counter()-started), s)


if __name__ == '__main__':
    main()
