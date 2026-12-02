# SPDX-License-Identifier: BSL-1.0
"""S7a: the search-context dataset. Boundary contexts met by recursive PDCFR+ search, with exact local targets.

A context is (game, cut, boundary observation, raw entry ranges of both seats per native type). Contexts come from:
  search       outer-iterate ranges at every boundary state and seat update of native search trajectories (fixed
               S4 rule, tau = 1e-2, nested PDCFR+ 256 / LD6 32 iterations, 1,024 / 32 rounds); Leduc rounds are
               sampled on a fixed grid, LD6 keeps all 32;
  rejected     the subset of search contexts from neural-check trajectories (S6 frozen network) where the
               reconstructed candidate failed the exact check (flag `rejected`; candidate gap recorded);
  rare-tiny / rare-zero   a copy of a search context with one positive type of one seat set to 1e-6 x the seat's
               maximum, or to zero (every 4th context, seat and type drawn from the trajectory seed);
  forced       forced entry at the fragile boundary states (Leduc obs 50/53 at d5, LD6 obs 2 at d2 and its
               descendant obs 4 at d4): the deviating seat's range set to one for every type;
  equilibrium  the ranges of the high-accuracy full-depth reference equilibrium at every boundary state of a cut;
  perturbed / dirichlet   test draws: held-out search ranges times exp(N(0, 1)) per type, and Dirichlet(1) ranges.
Trajectories: seed 0 is the uniform-start S6 benchmark trajectory (stored and neural-check modes; never trained on);
seeds 1-4 start PDCFR+ from a random current policy (Dirichlet(1) rows over legal actions, numpy default_rng(seed)),
with zero regrets, averages, innovation and clock. Splits: train = seeds 1 (stored), 2 (check) and the equilibrium
contexts; heldout = seeds 3 (stored), 4 (check); test = perturbed and dirichlet draws around seed-3 contexts (rng seed
1000 + cut index); benchmark = seed 0. Derived rare/forced copies inherit their source's split.

Targets (`ns.local_solve`, procedural): nested PDCFR+ from a fresh state at the context's ranges until the exact
conditional saddle gap is <= 1e-5 (checked every 32 iterations, at most 8,192); the residual gap and iteration count
are stored per context. Stored per context: the target continuation policy (global rows of the subtree, float32),
the typed best-response conditional values (`br`, seat units = rule payoff / units), the typed on-policy conditional
values (`onpolicy`, both seats follow the target), the counterfactual masses (rescaled ranges), all in channel space.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import load
from neural_boundary import CHECKPOINTS, FrozenNetwork, Provider

ROOT = Path(__file__).resolve().parent.parent
CUTS = {'leduc': ('round', 'd2', 'd4', 'd5'), 'ld6': ('d2', 'd4')}
KINDS = ('equilibrium', 'search', 'rare-tiny', 'rare-zero', 'forced', 'perturbed', 'dirichlet')
SPLITS = ('train', 'heldout', 'test', 'benchmark')
MODES = ('stored', 'check')
FORCED = {('leduc', 'd5'): (50, 53), ('ld6', 'd2'): (2,), ('ld6', 'd4'): (4,)}
TRAJECTORIES = [(0, 'stored', 'benchmark'), (0, 'check', 'benchmark'), (1, 'stored', 'train'), (2, 'check', 'train'),
                (3, 'stored', 'heldout'), (4, 'check', 'heldout')]
TARGET_TOLERANCE, TARGET_CHECK, TARGET_MAX = 1e-5, 32, 8192


def settings(game):
    return dict(rounds=32, iterations=32, low=4) if game == 'ld6' else dict(rounds=1024, iterations=256, low=16)


def sample_rounds(game):
    if game == 'ld6':
        return set(range(1, 33))
    return {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024}


def random_start(ns, search, game, seed):
    info = ns.game_info(game)
    rng = np.random.default_rng(seed)
    st = search.state()
    cur = np.zeros_like(st['current'])
    for i, n in enumerate(info['counts']):
        cur[i, :n] = rng.dirichlet(np.ones(n))
    z = np.zeros_like(cur)
    search.set_state(cur, z, z, z, np.zeros_like(st['clock']), 0)


def trajectory(ns, net, game, cut, seed, mode):
    cfg = settings(game)
    adaptive = dict(rule=0, low=cfg['low'], check=cfg['low'], tolerance=1e-2)
    if mode == 'check':
        adaptive.update(neural=True, forget=True)
    s = ns.Search(game, 'materialized', cut, 'nested', nested_iterations=cfg['iterations'], adaptive=adaptive)
    if seed > 0:
        random_start(ns, s, game, seed)
    if mode == 'check':
        s.set_neural(Provider(net, s))
    grid = sample_rounds(game)
    seen, rnd, upd = [], [0], [0]

    def observe(queries):
        upd[0] += 1
        if rnd[0] in grid:
            for q in queries:
                seen.append(dict(round=rnd[0], update=(upd[0] - 1) % 2, state=q['state'], observation=q['observation'],
                                 range0=np.asarray(q['range0']), range1=np.asarray(q['range1'])))
    s.set_observer(observe)
    for r in range(1, cfg['rounds'] + 1):
        rnd[0] = r
        s.advance(1)
    rejected = {}
    if mode == 'check':
        log = s.neural_log()
        order = {}
        for k in range(len(log['round'])):
            r = int(log['round'][k])
            order.setdefault(r, []).append((int(log['observation'][k]), float(log['gap'][k]), int(log['accepted'][k])))
        by_round = {}
        for c in seen:
            by_round.setdefault(c['round'], []).append(c)
        for r, cs in by_round.items():
            for c, (o, g, ok) in zip(cs, order.get(r, [])):
                if o != c['observation']:
                    raise RuntimeError('neural log and observer disagree')
                c['candidate_gap'], c['rejected'] = g, 1 - ok
    rows_below = {int(b['observation']): len(r) for b, r in zip(s.info()['boundary'], s.continuation_rows())}
    return seen, rows_below, s.info()['boundary']


def channel(boundary, o, s, x, T):
    out = np.zeros(T)
    out[np.asarray(boundary[o][f'channels{s}'])] = x
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--cut', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--target-init', default='fresh', choices=('fresh', 'reference'),
                        help="'reference': consistent-selection targets, the nested solve starts from the reference "
                             "equilibrium's continuation with compatible regrets (scale 16, clock 16; S7e)")
    args = parser.parse_args()
    ns = load()
    game, cut = args.game, args.cut
    net = FrozenNetwork(ROOT/CHECKPOINTS[game][0])
    T, A = net.T, net.A
    cut_index = CUTS[game].index(cut)
    contexts = []
    t0 = perf_counter()
    boundary = None
    rows_below = None
    for seed, mode, split in TRAJECTORIES:
        seen, rows_below, binfo = trajectory(ns, net, game, cut, seed, mode)
        boundary = {int(b['observation']): b for b in binfo}
        rng = np.random.default_rng(100 + seed)
        for k, c in enumerate(seen):
            c.update(kind='search', split=split, seed=seed, mode=mode)
            contexts.append(c)
            if k % 4 == 3:          # rare-type copy
                d = dict(c, kind='rare-tiny' if (k//4) % 2 == 0 else 'rare-zero', rejected=-1, candidate_gap=np.nan)
                s_ = int(rng.integers(2))
                x = d[f'range{s_}'].copy()
                pos = np.flatnonzero(x > 0)
                if len(pos):
                    j = int(rng.choice(pos))
                    x[j] = 1e-6*x.max() if d['kind'] == 'rare-tiny' else 0.
                    d[f'range{s_}'] = x
                    contexts.append(d)
            if c['observation'] in FORCED.get((game, cut), ()):
                dev = 1 - int(boundary[c['observation']]['actor'])
                d = dict(c, kind='forced', rejected=-1, candidate_gap=np.nan)
                d[f'range{dev}'] = np.ones_like(d[f'range{dev}'])
                contexts.append(d)
        print(game, cut, seed, mode, len(seen), f'{perf_counter() - t0:.0f}s', flush=True)
    # equilibrium contexts: reference ranges at every boundary state
    ref = np.load(ROOT/'results'/'native-search'/'reference'/f'{game}.npz')['policy']
    prof = ns.Search(game, 'procedural', cut, 'profile')
    for seat in (0,):
        for d in prof.boundary_values(np.ascontiguousarray(ref), seat):
            o = int(d['observation'])
            contexts.append(dict(round=-1, update=-1, state=[int(b['observation']) for b in prof.info()['boundary']].index(o),
                                 observation=o, range0=d['range0'], range1=d['range1'], kind='equilibrium',
                                 split='train', seed=-1, mode='', rejected=-1, candidate_gap=np.nan))
    # test draws around held-out (seed 3) search contexts
    rng = np.random.default_rng(1000 + cut_index)
    base = [c for c in contexts if c['seed'] == 3 and c['kind'] == 'search']
    for c in base[::4]:
        for kind in ('perturbed', 'dirichlet'):
            d = dict(c, kind=kind, split='test', rejected=-1, candidate_gap=np.nan)
            for s_ in (0, 1):
                x = c[f'range{s_}']
                d[f'range{s_}'] = x*np.exp(rng.standard_normal(len(x))) if kind == 'perturbed' else rng.dirichlet(np.ones(len(x)))
            contexts.append(d)
    for c in contexts:
        c.setdefault('rejected', -1)
        c.setdefault('candidate_gap', np.nan)
    print(game, cut, 'contexts', len(contexts), flush=True)
    # targets
    n = len(contexts)
    out = dict(observation=np.zeros(n, np.int32), state=np.zeros(n, np.int32), kind=np.zeros(n, np.int8),
               split=np.zeros(n, np.int8), seed=np.zeros(n, np.int16), mode=np.zeros(n, np.int8),
               round=np.zeros(n, np.int32), update=np.zeros(n, np.int8), rejected=np.zeros(n, np.int8),
               candidate_gap=np.zeros(n), range=np.zeros((n, 2, T)), target_gap=np.zeros(n),
               target_iterations=np.zeros(n, np.int32), br=np.zeros((n, 2, T)), onpolicy=np.zeros((n, 2, T)),
               mass=np.zeros((n, 2, T)), rows_below=np.zeros(n, np.int32), policy_offset=np.zeros(n + 1, np.int64))
    rows_all, pol_all = [], []
    total = 0
    t1 = perf_counter()
    if args.target_init == 'reference':
        ref_local = {int(r['observation']): np.asarray(r['rows']) for r in ns.Local(game, cut).rows()}
    for k, c in enumerate(contexts):
        o = c['observation']
        r0, r1 = np.ascontiguousarray(c['range0'], float), np.ascontiguousarray(c['range1'], float)
        if args.target_init == 'reference':
            sol = ns.local_solve(game, cut, o, r0, r1, TARGET_MAX, TARGET_TOLERANCE, TARGET_CHECK, 'procedural',
                                 init_policy=np.ascontiguousarray(ref[ref_local[o]]), regret_scale=16., clock=16)
        else:
            sol = ns.local_solve(game, cut, o, r0, r1, TARGET_MAX, TARGET_TOLERANCE, TARGET_CHECK, 'procedural')
        out['observation'][k], out['state'][k] = o, c['state']
        out['kind'][k], out['split'][k] = KINDS.index(c['kind']), SPLITS.index(c['split'])
        out['seed'][k], out['mode'][k] = c['seed'], MODES.index(c['mode']) if c['mode'] else -1
        out['round'][k], out['update'][k] = c['round'], c['update']
        out['rejected'][k], out['candidate_gap'][k] = c['rejected'], c['candidate_gap']
        for s_, x in enumerate((r0, r1)):
            out['range'][k, s_] = channel(boundary, o, s_, x, T)
            out['br'][k, s_] = channel(boundary, o, s_, sol[f'values{s_}'], T)
            out['onpolicy'][k, s_] = channel(boundary, o, s_, sol[f'onpolicy{s_}'], T)
            out['mass'][k, s_] = channel(boundary, o, s_, sol[f'mass{s_}'], T)
        out['target_gap'][k], out['target_iterations'][k] = sol['gap'], sol['iterations']
        out['rows_below'][k] = rows_below[o]
        rows_all.append(np.asarray(sol['rows'], np.int32))
        pol_all.append(np.asarray(sol['policy'], np.float32))
        total += len(sol['rows'])
        out['policy_offset'][k + 1] = total
        if k % 500 == 0:
            print(game, cut, 'targets', k, n, f'{perf_counter() - t1:.0f}s', flush=True)
    out['policy_rows'] = np.concatenate(rows_all)
    out['policy'] = np.concatenate(pol_all)
    meta = dict(game=game, cut=cut, types=T, width=A, kinds=KINDS, splits=SPLITS, modes=MODES, contexts=n,
                trajectories=TRAJECTORIES, settings=settings(game), sample_rounds=sorted(sample_rounds(game)),
                target=dict(solver='native nested PDCFR+ (2.3, 0, 5, alternating), procedural, ' +
                            ('fresh state' if args.target_init == 'fresh' else
                             'warm start from the reference equilibrium continuation, regrets 16 G pi, clock 16'),
                            init=args.target_init,
                            tolerance=TARGET_TOLERANCE, check=TARGET_CHECK, max_iterations=TARGET_MAX),
                check_network=CHECKPOINTS[game][0], optimizer='PDCFR+ (2.3, 0, 5, alternating), fixed S4 rule tau 1e-2',
                seconds=perf_counter() - t0)
    np.savez_compressed(args.output, **out)
    Path(str(args.output).replace('.npz', '.json')).write_text(json.dumps(meta, indent=1) + '\n')
    print(game, cut, 'done', n, f'{perf_counter() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
