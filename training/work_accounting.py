# SPDX-License-Identifier: BSL-1.0
"""S8b: depth versus local-iteration work accounting and error-source separation (instrumentation; no campaign).

`account(game, horizon, iterations, rounds)` runs one native depth-limited search (exact nested boundary, fixed S4
rule at tau, or fixed iterations with tau = 0) and separates
  work   prefix (outer PDCFR+ histories), local optimization (nested solve histories), acceptance (exact checks of
         candidates), deployment (continuation histories) and boundary evaluations; total = their sum;
  errors deployed      exact exploitability of the deployed (stitched) profile;
         outer         exact exploitability of the prefix average completed by exact re-solves at the frontier
                       (DecisionSearch at tau_exact): the outer trajectory's error with near-exact continuations;
         deployment    deployed - outer (what the deployment's continuations add or remove; can be negative);
         local         residual gaps of the nested solves (max, mean, last) from the engine's evaluation log;
         leaf          0 with the exact nested boundary (an approximate evaluator's leaf error is measured by the exact
                       check of its candidates, S6/S7);
depth and local iterations are independent resources (the horizon and `iterations`).
`pareto(points)` and `work_at(points, target)` give matched-work and matched-exploitability comparisons over measured
points; they interpolate nothing beyond the measured points (work_at returns the least measured work reaching the
target, or None).
"""

import numpy as np

from decision_search import DecisionSearch
from native_search import load

WORK = ('histories', 'nested_histories', 'provisional_histories', 'continuation_histories', 'boundary_histories')


def account(game, horizon, iterations, rounds, tau=1e-2, check=16, tau_exact=1e-6, module=None):
    ns = module or load()
    adaptive = dict(rule=0, low=check, check=check, tolerance=tau, commitments=True)
    search = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=iterations, adaptive=adaptive)
    search.advance(rounds)
    profile = search.stitch_accumulated()
    w = search.work()
    work = dict(prefix=int(w['histories']), local=int(w['nested_histories']), acceptance=int(w['provisional_histories']),
                deployment=int(w['continuation_histories']), boundary=int(w['boundary_histories']))
    work['total'] = sum(work.values())
    log = search.evaluation_log()
    gaps = np.asarray(log['gap'], float)
    gaps = gaps[np.isfinite(gaps)]
    deployed = float(ns.exploit(game, profile))
    info = search.info()
    if info['boundary']:
        resolver = DecisionSearch(ns, game, horizon, tau=tau_exact, iterations=1 << 14, check=check)
        completed, records = resolver.deploy(profile)
        outer = float(ns.exploit(game, completed))
        exhausted = sum(r['status'] == 'exhausted' for r in records)
    else:
        outer, exhausted = deployed, 0
    return dict(game=game, horizon=horizon, iterations=iterations, rounds=rounds, tau=tau, work=work,
                errors=dict(deployed=deployed, outer=outer, deployment=deployed - outer, leaf=0.,
                            local_max=float(gaps.max()) if len(gaps) else 0., local_mean=float(gaps.mean()) if len(gaps) else 0.,
                            local_last=float(w['nested_gap_last'])),
                outer_resolves_exhausted=int(exhausted), evaluations=int(len(log['gap'])))


def pareto(points):
    """Points (work, exploit) not dominated by another point with <= work and <= exploit (one strictly)."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    out, best = [], np.inf
    for work, err in pts:
        if err < best:
            out.append((work, err))
            best = err
    return out


def work_at(points, target):
    """Least measured work whose exploitability is <= target (matched exploitability), or None."""
    ok = [w for w, e in points if e <= target]
    return min(ok) if ok else None


def exploit_at(points, budget):
    """Least measured exploitability within a work budget (matched work), or None."""
    ok = [e for w, e in points if w <= budget]
    return min(ok) if ok else None
