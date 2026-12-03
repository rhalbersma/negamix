# SPDX-License-Identifier: BSL-1.0
"""Arm (d): certificates for selective repair INSIDE one search invocation (the coordinator's question 5).

One search invocation = one native depth-limited search at a fixed root, run for R outer PDCFR+ rounds; after each
round the S4 stored-continuation rule maintains the frontier: every held continuation is checked exactly at the new
entry ranges (Local.check, ranged conditional saddle gap) and re-solved iff its gap exceeds tau. That per-round check
is real search work (the frontier values the integrated baseline credits to arm (b) are its by-product).

Arm (d) replaces each S4 check by a certified screen where it can. For a region with valid caps for both seats
(V1: its continuation is the one certified; V2: caps at the current ranges), the engine's gap
    gap = (x0 . B0(x1) + x1 . B1(x0)) / sum_h c x0 x1        (cpp/include/negamix/search/evaluators.hpp)
is bounded by the same expression with the caps in place of B (B_i are exploiter-type raw BR CFVs, which the caps
bound from above, and the ranges are nonnegative). If the bound is <= tau the region is held WITHOUT the check: the
exact check would have held it too, so the search trajectory is identical to the S4 search (asserted against the
exact gap, which is computed as an uncharged oracle). Otherwise the exact check runs as in S4 ("re-check only the
regions whose caps fail"). A re-solved region loses its caps (conservative rule). Caps are certified after a region
has passed `certify_after` consecutive exact checks (0: right after its solve), reusing the values of that check or
solve as the certification point; certification costs the nh unit-range checks per seat.

The decision certificate of each round uses exact values where a check or solve ran and cap values where the check
was skipped; a rejected decision pays the exact checks of the skipped regions (fallback). The baseline is the S4
search plus the integrated arm (b): every held region checked every round, decision values exact.

Relation to the other arms: same caps and validity conditions as arm (c); arm (c) spends them on the decision
certificate across rounds, arm (d) on the search's own hold test. They coincide only in what is certified per region,
not in what is saved: arm (c) can save only frontier values the search already has, arm (d) saves the checks.
"""

import time

import numpy as np

from envelope_native import ALLOC, CapStore, Setting, profile_of


def bound(store, setting, k, x0, x1):
    """Certified upper bound on the ranged conditional saddle gap of region k (None if the joint mass is 0)."""
    m0, _ = setting.raw_mass(k, x0, x1)
    joint = float(x0 @ m0)
    if not joint > 0:
        return None
    c0 = store.value(k, 0, x1)
    c1 = store.value(k, 1, x0)
    return (float(x0 @ c0) + float(x1 @ c1))/joint


def gap_of(setting, k, x0, x1, vals):
    m0, _ = setting.raw_mass(k, x0, x1)
    joint = float(x0 @ m0)
    return (float(x0 @ vals[0]) + float(x1 @ vals[1]))/joint if joint > 0 else float('nan')


def invocation(module, game, horizon, rounds, tau=1e-2, iterations=256, check=16, trunk='average',
               certify_after=1, eps=1e-3, screen=True):
    """One search invocation with the S4 rule, screened by caps when `screen`. Returns the ledger (dict)."""
    s = Setting(module, game, horizon)
    search = module.Search(game, 'materialized', horizon, 'nested', nested_iterations=iterations,
                           adaptive=dict(rule=0, low=check, check=check, tolerance=tau, commitments=True))
    nb = len(s.boundary)
    store = CapStore(s)
    conts, held = [None]*nb, [0]*nb
    L = dict(rounds=0, checks_run=0, checks_run_visits=0, checks_skipped=0, checks_skipped_visits=0, solves=0,
             solve_visits=0, certifications=0, certification_visits=0, fallback_visits=0, trunk_visits=0,
             screen_failed=0, bound_violations=0, trajectory_mismatches=0, decision_violations=0, unsafe=0,
             accepted=0, rejected=0, seconds_screen=0., seconds_checks=0., peak=0, slack=[], tightness=[],
             lifetimes_rounds=[])
    born = {}
    v_ref = [None, None]
    for r in range(1, rounds + 1):
        search.advance(1)
        st = search.state()
        raw = st['average'] if trunk == 'average' else st['current']
        tp = np.zeros((s.n, s.width))
        for i in range(s.n):
            c = s.counts[i]
            z = raw[i, :c].sum()
            tp[i, :c] = raw[i, :c]/z if z > 0 else 1./c
        leaves, skipped = [], []
        for k in range(nb):
            x0, x1 = s.ranges(tp, k)
            vals = None
            if conts[k] is not None:
                keep = None
                if screen and (k, 0) in store.caps and (k, 1) in store.caps:
                    t0 = time.perf_counter()
                    mem = ALLOC.start()
                    b = bound(store, s, k, x0, x1)
                    if mem is not None:
                        L['peak'] = max(L['peak'], ALLOC.stop(mem))
                    L['seconds_screen'] += time.perf_counter() - t0
                    # oracle (uncharged): the exact check the S4 search would have run
                    ovals, on = s.exact(k, x0, x1, conts[k])
                    ogap = gap_of(s, k, x0, x1, ovals)
                    if b is None or b <= tau:
                        keep = True
                        L['checks_skipped'] += 1
                        L['checks_skipped_visits'] += on
                        if b is not None:
                            L['tightness'].append(b - ogap)
                            L['bound_violations'] += int(b < ogap - 1e-12)
                        L['trajectory_mismatches'] += int(np.isfinite(ogap) and ogap > tau)
                        skipped.append((k, on))
                        vals = (store.value(k, 0, x1), store.value(k, 1, x0))
                    else:
                        L['screen_failed'] += 1
                if keep is None:
                    t0 = time.perf_counter()
                    chk = s.local.check(s.obs[k], np.ascontiguousarray(x0), np.ascontiguousarray(x1),
                                        np.ascontiguousarray(conts[k]))
                    L['seconds_checks'] += time.perf_counter() - t0
                    L['checks_run'] += 1
                    L['checks_run_visits'] += int(chk['histories'])
                    keep = not np.isfinite(chk['gap']) or chk['gap'] <= tau
                    m0, m1 = s.raw_mass(k, x0, x1)
                    vals = (np.asarray(chk['values0'])*m0, np.asarray(chk['values1'])*m1)
                    if keep:
                        held[k] += 1
                if keep:
                    leaves.append(vals)
                    if screen and held[k] >= certify_after and (k, 0) not in store.caps:
                        for d in (0, 1):
                            L['certification_visits'] += store.certify(k, d, x0, x1, conts[k], at=vals)
                            L['certifications'] += 1
                        born[k] = r
                    continue
            # (re)solve: caps of this region are refused (V1)
            if k in born:
                L['lifetimes_rounds'].append(r - born.pop(k))
            store.caps.pop((k, 0), None)
            store.caps.pop((k, 1), None)
            sol = s.local.solve(s.obs[k], x0, x1, iterations, tau, check)
            conts[k] = np.asarray(sol['policy'])
            L['solves'] += 1
            L['solve_visits'] += int(sol['work']['nested_histories'])
            held[k] = 0
            m0, m1 = s.raw_mass(k, x0, x1)
            vals = (np.asarray(sol['values0'])*m0, np.asarray(sol['values1'])*m1)
            leaves.append(vals)
            if screen and certify_after == 0:
                for d in (0, 1):
                    L['certification_visits'] += store.certify(k, d, x0, x1, conts[k], at=vals)
                    L['certifications'] += 1
                born[k] = r
        # decision certificate from this round's leaves (exact where checked or solved, caps where skipped)
        br = module.best_responses(game, profile_of(s, tp, conts))
        rejected = False
        for d in (0, 1):
            v, n = s.trunk_value(d, tp, {(k, t): x for k in range(nb) for t, x in enumerate(leaves[k][d])})
            L['trunk_visits'] += n
            exact = float(br[d])
            L['slack'].append(v - exact)
            L['decision_violations'] += int(v < exact - 1e-12)
            if v_ref[d] is not None and v <= v_ref[d] + eps:
                L['accepted'] += 1
                L['unsafe'] += int(exact > v_ref[d] + eps + 1e-12)
            else:
                L['rejected'] += 1
                v_ref[d] = exact
                rejected = True
        if rejected:                 # exact values of the skipped regions, once per decision
            L['fallback_visits'] += sum(on for _, on in skipped)
        L['rounds'] = r
    L['alive_rounds'] = [rounds - b + 1 for b in born.values()]
    return L


def net(L):
    """Frontier visits the S4 search would spend on checks, minus what arm (d) spends (checks run, certification,
    fallbacks). Solves are identical in both (same trajectory) and excluded."""
    return L['checks_skipped_visits'] - L['certification_visits'] - L['fallback_visits']
