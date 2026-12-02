# SPDX-License-Identifier: BSL-1.0
"""S5b: compact strategic commitments at the deployed prefix, exact LP witnesses against the materialized average.

For each run (fixed reference rule) the deployed prefix (trunk) is held fixed and the continuation below every
boundary state is reconstructed for both seats in several ways, then evaluated exactly:

* oracle        the materialized realization-weighted continuation average (S2), Theta(rows below);
* replay        S5a log replay (bitwise check only);
* resolve       S2 control: re-solve each boundary state at the deployed (average) ranges;
* gadget-exact  max-margin LP per (state, seat) under the opponent's exact typed counterfactual values against the
                oracle (fixed-trunk commitment, Burch et al.): needs the oracle once, then Theta(boundary types);
* gadget-run    the same LP under the running bound accumulated during the search (`commitments`): Theta(boundary
                types) online, no oracle at any time; bound >= the oracle's values by convexity;
* trunk-LP      exact min over each seat's whole continuation of the opponent's global best response with the
                trunk fixed (D2 minimax over all rows below the horizon): no stored commitment, full-subgame LP.

Per-type checks are exact (typed counterfactual values recomputed from the assembled profile). The running bound
is certified by d's exact trunk best response with the bound in place of the typed values (`cert`).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from compact_commitments import Exact
from d2_oracle import D2Oracle
from native_search import load
from run_native_search import reference_policy
from search_diagnostics import FRAGILE, Diagnostics

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [('kuhn', 'd1', 1024), ('kuhn13', 'd1', 1024), ('kuhn13', 'd2', 1024), ('leduc', 'd2', 1024),
           ('leduc', 'round', 1024), ('leduc', 'd4', 1024), ('leduc', 'd5', 1024), ('ld6', 'd2', 32), ('ld6', 'd4', 32)]
TINY = 1e-6


def settings(game):
    if game == 'ld6':
        return dict(nested_iterations=32, adaptive=dict(rule=0, low=4, check=4, tolerance=1e-2))
    return dict(nested_iterations=256, adaptive=dict(rule=0, low=16, check=16, tolerance=1e-2))


def diag(diagnostics, p, e):
    if diagnostics is None:
        return None
    out = {}
    for row in diagnostics.report(p, e, forced=True):
        out[str(row['observation'])] = dict(gain=row['substitution_gain'], margin_brcont=row['max_margin_brcont'],
                                            forced_margin_brcont=row['forced']['max_margin_brcont'])
    return out


def evaluate(ns, E, game, p, boundary, bounds, diagnostics):
    """Exploitability, per-seat best responses and exact per-type violations of p against bounds[(obs, r)]."""
    e = ns.exploit(game, p)
    br = ns.best_responses(game, p)
    worst, worst_rel = -np.inf, -np.inf
    for o in boundary:
        row, term = E.under(o)
        for r in (0, 1):
            if (o, r) not in bounds:
                continue
            U, mass = bounds[(o, r)]
            v = E.opponent_values(p, o, r, row, term)
            for c in set(v) | set(U):
                x = v.get(c, 0.) - U.get(c, 0.)
                worst = max(worst, x)
                if mass > 0:
                    worst_rel = max(worst_rel, x / mass)
    return dict(exploit=e, best_responses=list(br), violation=worst, violation_relative=worst_rel,
                diagnostics=diag(diagnostics, p, e))


def run(ns, game, horizon, rounds):
    kw = settings(game)
    diagnostics, reference_exploit = None, None
    if game in FRAGILE:
        reference, reference_exploit, _ = reference_policy(game, ROOT / 'results' / 'native-search' / 'reference' / f'{game}.npz')
        diagnostics = Diagnostics(game, reference)
    # trajectory and time without / with the running commitments
    plain = ns.Search(game, 'materialized', horizon, 'nested', **kw)
    t0 = perf_counter()
    plain.advance(rounds)
    plain_seconds = perf_counter() - t0
    akw = dict(kw, adaptive=dict(kw['adaptive'], commitments=True, replay_log=True))
    search = ns.Search(game, 'materialized', horizon, 'nested', **akw)
    t0 = perf_counter()
    search.advance(rounds)
    commit_seconds = perf_counter() - t0
    oracle = search.stitch_accumulated()
    same = all(plain.state()[k].tobytes() == search.state()[k].tobytes() for k in ('current', 'regret', 'average', 'innovation')) \
        and plain.stitch_accumulated().tobytes() == oracle.tobytes()
    replay = search.stitch_replay()
    resolve = search.stitch(True)
    info = search.info()
    boundary = [b['observation'] for b in info['boundary']]
    commits = search.commitments()
    E = Exact(game)
    exact_bounds, run_bounds, masses = {}, {}, {}
    for k, b in enumerate(info['boundary']):
        o = b['observation']
        row, term = E.under(o)
        for r in (0, 1):
            d = 1 - r
            U = E.opponent_values(oracle, o, r, row, term)
            weight = commits[k][f'weight{r}']
            ub = commits[k][f'bound{r}'] / weight
            R = {int(c): float(ub[t]) for t, c in enumerate(b[f'channels{d}'])}
            xr = E.realization(oracle, r)
            mass = 0.
            for i in np.flatnonzero(row & (E.seats == r)):
                j, a = E.parents[i]
                if j < 0 or not row[j]:
                    mass = max(mass, 1. if j < 0 else xr[j, a])
            masses[(o, r)] = mass
            exact_bounds[(o, r)] = (U, mass)
            run_bounds[(o, r)] = (R, mass)
    loose = [run_bounds[key][0].get(c, 0.) - exact_bounds[key][0].get(c, 0.)
             for key in exact_bounds for c in set(exact_bounds[key][0]) | set(run_bounds[key][0])]
    out = dict(game=game, horizon=horizon, rounds=rounds, boundary_states=len(boundary),
               rows=len(E.counts), rows_below=len(E.counts) - info['rows'], trajectory_unchanged=same,
               replay_bitwise=replay.tobytes() == oracle.tobytes(), search_seconds=plain_seconds,
               search_seconds_with_commitments=commit_seconds,
               oracle_bytes=search.replay_info()['oracle_bytes'], commitment_bytes=search.replay_info()['commitment_bytes'],
               reference_exploit=reference_exploit,
               zero_mass=sum(1 for m in masses.values() if m <= 0.), tiny_mass=sum(1 for m in masses.values() if 0. < m < TINY),
               pairs=len(masses), bound_minus_exact=dict(min=min(loose), max=max(loose), mean=float(np.mean(loose))))
    witnesses = dict(oracle=oracle, resolve=resolve)
    lp = {}
    for name, bounds in (('gadget-exact', exact_bounds), ('gadget-run', run_bounds)):
        p = oracle.copy()
        eps, seconds, size = -np.inf, 0., 0
        for o in boundary:
            row, _ = E.under(o)
            for r in (0, 1):
                q, e, sz = E.witness(oracle, o, r, bounds[(o, r)][0])
                m = row & (E.seats == r)
                p[m] = q[m]
                eps = max(eps, e)
                seconds += sz['seconds']
                size = max(size, sz['variables'])
        witnesses[name] = p
        lp[name] = dict(eps_max=eps, seconds=seconds, max_variables=size)
    # trunk-conditioned global min-max (no commitment)
    t0 = perf_counter()
    try:
        D = D2Oracle(game)
        below = ~info['active']
        p = oracle.copy()
        size = 0
        for r in (0, 1):
            region = np.flatnonzero(below & (D.seats == r))
            if not len(region):
                continue
            _, q, sz = D.minimax(oracle, region)
            p[region] = q[region]
            x = E.realization(p, r)
            for i in region:  # rows the seat never reaches under the LP solution: uniform (payoff-irrelevant)
                j, a = D.parents[i]
                if j >= 0 and x[j, a] <= 0.:
                    p[i] = 0.
                    p[i, :D.counts[i]] = 1. / D.counts[i]
            size = max(size, sz['variables'])
        witnesses['trunk-LP'] = p
        lp['trunk-LP'] = dict(seconds=perf_counter() - t0, max_variables=size)
    except (RuntimeError, MemoryError) as error:
        lp['trunk-LP'] = dict(failed=str(error), seconds=perf_counter() - t0)
    out['lp'] = lp
    out['witnesses'] = {name: evaluate(ns, E, game, p, boundary, exact_bounds if name != 'gadget-run' else run_bounds,
                                       diagnostics) for name, p in witnesses.items()}
    cert = [E.trunk_best_response(oracle, d, boundary, {o: run_bounds[(o, 1 - d)][0] for o in boundary}) for d in (0, 1)]
    out['running_certificate'] = dict(best_responses=cert, exploit=sum(cert) / 2)
    # tiny-range probe: the same LP at range x 1e-9, with and without normalization by the entry mass
    probe = []
    for o in boundary[:4]:
        for r in (0, 1):
            if masses[(o, r)] <= 0.:
                continue
            U = exact_bounds[(o, r)][0]
            row, term = E.under(o)
            for normalize in (True, False):
                try:
                    q, e, _ = E.witness(oracle, o, r, U, normalize=normalize, probe_scale=1e-9)
                except RuntimeError as error:
                    probe.append(dict(observation=o, seat=r, normalize=normalize, failed=str(error)))
                    continue
                pp = oracle.copy()
                m = row & (E.seats == r)
                pp[m] = q[m]
                v = E.opponent_values(pp, o, r, row, term)
                probe.append(dict(observation=o, seat=r, normalize=normalize,
                                  violation_relative=max(v.get(c, 0.) - U.get(c, 0.) for c in set(v) | set(U)) / masses[(o, r)]))
    out['tiny_probe'] = probe
    print(game, horizon, rounds, {k: round(v['exploit'], 6) for k, v in out['witnesses'].items()},
          'cert', round(out['running_certificate']['exploit'], 6), flush=True)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--only', default=None, help='game:horizon')
    args = parser.parse_args()
    ns = load()
    rows = []
    for game, horizon, rounds in CONFIGS:
        if args.only and args.only != f'{game}:{horizon}':
            continue
        rows.append(run(ns, game, horizon, rounds))
        Path(args.output).write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
