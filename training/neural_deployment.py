# SPDX-License-Identifier: BSL-1.0
"""S6c: compact deployment. Neural reconstruction combined with the S5 running commitments, at the deployed prefix.

For every S6b run (its deployed prefix = the prefix rows of its oracle profile, held fixed) the continuation below
every boundary state is deployed, for both seats, as:
* oracle        the materialized continuation average (diagnostic reference only; Theta(rows below));
* gadget-exact  max-margin LP under the opponent's exact typed values against the oracle (needs the oracle once);
* gadget-run    max-margin LP under the running bound accumulated during the search (Theta(boundary types));
* neural        the network's continuation reconstructed at the deployed (average) boundary ranges, uncorrected;
* neural+LP     the neural continuation where it meets the running commitment per type (exact post-check), the
                gadget-run LP witness where it does not (correction under the commitment).
Per-type checks are exact (S5b `Exact`); certificates are d's exact trunk best response with the running bound; the
controls are zero/tiny entry mass and forced-entry deterrence (Leduc obs 50/53, LD6 obs 2).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from commitment_witnesses import diag
from compact_commitments import Exact
from native_search import contiguous, load
from neural_boundary import FrozenNetwork
from run_native_search import reference_policy
from search_diagnostics import FRAGILE, Diagnostics

ROOT = Path(__file__).resolve().parent.parent
TINY = 1e-6
MODES = ('stored', 'cold', 'check', 'init', 'values')


def deployed_ranges(ns, game, horizon, p):
    s = ns.Search(game, 'procedural', horizon, 'profile')
    out = {}
    for seat in (0, 1):
        for d in s.boundary_values(contiguous(p), seat):
            out[d['observation']] = (d['range0'], d['range1'], d['mass0'], d['mass1'])
    return out


def value_errors(E, p, boundary, bdict, ranges, rec):
    """Value head (at the deployed ranges) against the exact typed best-response values against p's continuation,
    by the type's own range at the deployed prefix: regular, tiny (< 1e-6 of the seat's maximum), zero."""
    out = {'regular': [], 'tiny': [], 'zero': []}
    for k, o in enumerate(boundary):
        row, term = E.under(o)
        for s in (0, 1):
            cfv = E.opponent_values(p, o, 1 - s, row, term)      # seat s's typed counterfactual best responses
            x, m = ranges[o][s], ranges[o][2 + s]
            top = x.max() if len(x) else 0.
            for t, c in enumerate(bdict[o][f'channels{s}']):
                if m[t] <= 0:
                    continue
                err = abs(rec[k][1 + s][t] - cfv.get(int(c), 0.)/m[t])
                out['zero' if x[t] == 0 else ('tiny' if x[t] < TINY*top else 'regular')].append(err)
    return {c: dict(n=len(v), mean=float(np.mean(v)) if v else None, max=float(np.max(v)) if v else None)
            for c, v in out.items()}


def excess(E, p, o, r, U, row, term):
    v = E.opponent_values(p, o, r, row, term)
    return max(v.get(c, 0.) - U.get(c, 0.) for c in set(v) | set(U))


def evaluate(ns, E, game, p, boundary, bounds, masses, diagnostics):
    e = ns.exploit(game, contiguous(p))
    worst, rel = -np.inf, -np.inf
    for o in boundary:
        row, term = E.under(o)
        for r in (0, 1):
            x = excess(E, p, o, r, bounds[(o, r)], row, term)
            worst = max(worst, x)
            if masses[(o, r)] > 0:
                rel = max(rel, x/masses[(o, r)])
    return dict(exploit=e, best_responses=list(ns.best_responses(game, contiguous(p))), excess=worst, excess_relative=rel,
                diagnostics=diag(diagnostics, contiguous(p), e))


def run(ns, net, data, profiles, diagnostics):
    game, horizon = data['game'], data['horizon']
    E = Exact(game)
    nested = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=1)
    info = nested.info()
    boundary = [b['observation'] for b in info['boundary']]
    rows_of = [np.asarray(r) for r in nested.continuation_rows()]
    bdict = {b['observation']: b for b in info['boundary']}
    out = []
    for run_ in data['runs']:
        mode = run_['mode']
        if mode not in MODES:
            continue
        oracle = profiles[mode]
        commits = run_['commitments']
        exact, running, masses = {}, {}, {}
        for k, b in enumerate(info['boundary']):
            o = b['observation']
            row, term = E.under(o)
            xr = {r: E.realization(oracle, r) for r in (0, 1)}
            for r in (0, 1):
                exact[(o, r)] = E.opponent_values(oracle, o, r, row, term)
                ub = np.asarray(commits[k][f'bound{r}'])/commits[k][f'weight{r}']
                running[(o, r)] = {int(c): float(ub[t]) for t, c in enumerate(b[f'channels{1 - r}'])}
                mass = 0.
                for i in np.flatnonzero(row & (E.seats == r)):
                    j, a = E.parents[i]
                    if j < 0 or not row[j]:
                        mass = max(mass, 1. if j < 0 else xr[r][j, a])
                masses[(o, r)] = mass
        witnesses = dict(oracle=oracle)
        timing = {}
        for name, bounds in (('gadget-exact', exact), ('gadget-run', running)):
            p = oracle.copy()
            t0 = perf_counter()
            for o in boundary:
                row, _ = E.under(o)
                for r in (0, 1):
                    q, _, _ = E.witness(oracle, o, r, bounds[(o, r)])
                    m = row & (E.seats == r)
                    p[m] = q[m]
            timing[name] = perf_counter() - t0
            witnesses[name] = p
        # neural reconstruction at the deployed (average) ranges
        t0 = perf_counter()
        ranges = deployed_ranges(ns, game, horizon, oracle)
        queries = [dict(state=k, observation=o, range0=ranges[o][0], range1=ranges[o][1]) for k, o in enumerate(boundary)]
        rec = net.reconstruct(bdict, queries, rows_of)
        verr = value_errors(E, oracle, boundary, bdict, ranges, rec)
        neural = oracle.copy()
        for k, (local, _, _) in enumerate(rec):
            neural[rows_of[k]] = local
        timing['neural'] = perf_counter() - t0
        witnesses['neural'] = neural
        # neural + correction under the running commitment
        t0 = perf_counter()
        corrected = neural.copy()
        kept = fixed = 0
        for o in boundary:
            row, term = E.under(o)
            for r in (0, 1):
                m = row & (E.seats == r)
                if not m.any():
                    continue
                if excess(E, neural, o, r, running[(o, r)], row, term) <= 0.:
                    kept += 1
                    continue
                q, _, _ = E.witness(neural, o, r, running[(o, r)])
                corrected[m] = q[m]
                fixed += 1
        timing['neural+LP'] = perf_counter() - t0 + timing['neural']
        witnesses['neural+LP'] = corrected
        cert = [E.trunk_best_response(oracle, d, boundary, {o: running[(o, 1 - d)] for o in boundary}) for d in (0, 1)]
        row = dict(mode=mode, search_exploit=run_['exploit'], certificate=sum(cert)/2,
                   zero_mass=sum(1 for m in masses.values() if m <= 0.),
                   tiny_mass=sum(1 for m in masses.values() if 0. < m < TINY), pairs=len(masses),
                   neural_kept=kept, neural_corrected=fixed, seconds=timing, value_error=verr,
                   commitment_bytes=int(sum(8*(len(c['bound0']) + len(c['bound1']) + 2) for c in commits)))
        row['witnesses'] = {}
        for name, p in witnesses.items():
            bounds = exact if name in ('oracle', 'gadget-exact') else running
            row['witnesses'][name] = evaluate(ns, E, game, p, boundary, bounds, masses, diagnostics)
        print(game, horizon, mode, {k: round(v['exploit']*1e3, 4) for k, v in row['witnesses'].items()},
              'cert', round(row['certificate']*1e3, 4), 'kept/fixed', kept, fixed,
              {k: f"{v['excess']:.1e}" for k, v in row['witnesses'].items()}, flush=True)
        out.append(row)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='S6b directory')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    rows = []
    nets = {}
    for path in sorted(Path(args.input).glob('*.json')):
        data = json.loads(path.read_text())
        game = data['game']
        profiles = dict(np.load(Path(args.input)/'profiles'/f'{path.stem}.npz'))
        if data['checkpoint'] not in nets:
            nets[data['checkpoint']] = FrozenNetwork(ROOT/data['checkpoint'])
        diagnostics = None
        if game in FRAGILE:
            reference, _, _ = reference_policy(game, ROOT/'results'/'native-search'/'reference'/f'{game}.npz')
            diagnostics = Diagnostics(game, reference)
        rows.append(dict(game=game, horizon=data['horizon'], checkpoint=data['checkpoint'], rounds=data['rounds'],
                         deployments=run(ns, nets[data['checkpoint']], data, profiles, diagnostics)))
        Path(args.output).write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
