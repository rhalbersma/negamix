# SPDX-License-Identifier: BSL-1.0
"""Envelope integration, milestone LD6 (perfect-recall Liar Die; outer cut d2: 5 frontier states, 6 x 6 types;
inner cut d4: 10 frontier states, 36 x 6 types). Writes results/native-envelope/ld6.json. Run it under the #112
counting allocator for native peaks:
    LD_PRELOAD=.../alloc_counter.so PYTHONMALLOC=malloc python envelope_ld6.py

A. Flat caps (the LP3 method, envelope_lp3.run) at d2 and at d4, on four native search dynamics each:
   held (S4 rule, tau 1e-2), held-3 (tau 1e-3), current (trunk current iterate), resolve (per-decision re-search);
   guarded plus every dropped condition and the joint drop.
B. Nested caps (envelope_nested, Lemma 3.1) on the d4 trajectories: outer caps at d2 derived from inner caps at d4,
   guarded plus every dropped nested condition (N1-N3) and their joint drop; and, on the same d4 profiles, flat d2
   caps (re-certified by d2 checks whenever anything in the region changes). Costs against arm (b) at d4.
C. Region-level adversarial regressions for N1-N3 (deterministic edits of one zone of a late d4-search profile).
D. Arm (d), certificates for selective repair inside one search invocation (envelope_screen): cap-screened S4 checks
   on Leduc d2 (a new arm; the LP3 arm-(c) results are unchanged), LD6 d2 and LD6 d4, against the S4 search.
E: one game, finite runs; no convergence or general efficiency claim.
"""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import envelope_native as E
import envelope_nested as N
import envelope_screen as S
from envelope_lp3 import run
from native_search import load

OUT = Path(__file__).resolve().parent.parent/'results'/'native-envelope'
DYNAMICS = dict(held=dict(trunk='average', tau=1e-2), held_3=dict(trunk='average', tau=1e-3),
                current=dict(trunk='current', tau=1e-2), resolve=dict(trunk='average', tau=1e-2, resolve=True))


def nested_run(ns, n, traj, variant, eps=1e-3):
    store, L, ref = N.NestedStore(n, variant), N.new_ledger(), [None, None]
    t0 = time.perf_counter()
    for _, tp, conts, _ in traj:
        P = E.profile_of(n.i, tp, conts)
        _, _, _, _, ref = N.decide(n, store, P, ref, eps, L)
    life = np.array(store.stats['lifetimes'], float).reshape(-1, 2)
    alive_rounds = [store.round - c['born'] + 1 for c in store.outer.values()]
    st = {k: v for k, v in store.stats.items() if k != 'lifetimes'}
    return dict(arm='nested', variant=variant, rounds=len(traj), **st,
                # outer caps at refusal: decisions served (reuses + 1) and outer rounds alive (they coincide here)
                outer_lifetime_decisions_mean=float((life[:, 0] + 1).mean()) if len(life) else None,
                outer_lifetime_rounds_mean=float(life[:, 1].mean()) if len(life) else None,
                outer_alive_rounds_mean=float(np.mean(alive_rounds)),
                violations=L['violations'], unsafe=L['unsafe'], accepted=L['accepted'], rejected=L['rejected'],
                visits={k: L[k] for k in ('exact', 'checks', 'middle', 'trunk', 'ranges', 'fallback')},
                net_avoided=N.net(L), seconds_nested=L['seconds'], native_peak=L['peak'] if E.ALLOC.active else None,
                cap_bytes=store.bytes(), slack_max=float(max(L['slack'])), slack_mean=float(np.mean(L['slack'])),
                wall=time.perf_counter() - t0)


def flat_outer_run(n, traj, eps=1e-3):
    """Flat d2 caps on the d4-search profiles: the region's continuation is the profile restricted to its rows."""
    o = n.o
    store, L, ref = E.CapStore(o), E.Ledger(), [None, None]
    for _, tp, conts, _ in traj:
        P = E.profile_of(n.i, tp, conts)
        _, _, _, _, ref = E.certify_decision(o, store, P, [np.ascontiguousarray(P[r]) for r in o.rows], ref, eps, L)
    return dict(arm='flat-d2-on-d4', variant='guarded', rounds=len(traj), certifications=L.certifications,
                reused=L.reused, refused=L.refused, violations=L.violations, unsafe=L.unsafe, visits=L.visits,
                net_vs_d2_exact=L.net(), seconds=L.seconds)


def main(held_rounds=200, resolve_rounds=40):
    ns = load()
    rows, trajs = [], {}
    for horizon in ('d2', 'd4'):
        for name, spec in DYNAMICS.items():
            rounds = resolve_rounds if spec.get('resolve') else held_rounds
            traj, row = run(ns, 'ld6', horizon, name, spec, rounds)
            trajs[(horizon, name)] = traj
            rows.append(dict(part='A', **row))
            print(horizon, name, {k: row[k] for k in ('resolves_per_decision', 'reuse_rate', 'refused', 'violations',
                                                     'unsafe', 'net_avoided', 'net_integrated',
                                                     'lifetime_with_alive_mean', 'native_peaks')}, flush=True)
            for variant in E.VARIANTS[1:] + (E.JOINT,):
                _, v = run(ns, 'ld6', horizon, name, spec, rounds, variant=variant, traj=traj)
                rows.append(dict(part='A', **v))
                print('  ', variant, v['violations'], v['unsafe'], flush=True)
    n = N.Nested(ns, 'ld6')
    for name in DYNAMICS:
        traj = trajs[('d4', name)]
        for variant in N.NestedStore.VARIANTS + (N.NestedStore.JOINT,):
            row = nested_run(ns, n, traj, variant)
            rows.append(dict(part='B', dynamics=name, **row))
            print('nested', name, variant, {k: row[k] for k in ('violations', 'unsafe', 'net_avoided',
                                                                 'inner_certifications', 'derivations',
                                                                 'outer_reused')}, flush=True)
        row = flat_outer_run(n, traj)
        rows.append(dict(part='B', dynamics=name, **row))
        print('flat d2 on d4', name, row['certifications'], row['violations'], row['net_vs_d2_exact'], flush=True)
    late = trajs[('d4', 'held')][-1]
    P = E.profile_of(n.i, late[1], late[2])
    for variant in N.NestedStore.VARIANTS + (N.NestedStore.JOINT,):
        row = N.region_regressions(n, P, variant)
        rows.append(dict(part='C', variant=variant, **row))
        print('region', variant, row, flush=True)
    for game, horizon, taus, rounds in (('leduc', 'd2', (1e-2, 5e-2), 300), ('ld6', 'd2', (1e-2, 1e-3), held_rounds),
                                        ('ld6', 'd4', (1e-2, 1e-3), held_rounds)):
        for tau in taus:
            for after in (0, 1, 2):
                t0 = time.perf_counter()
                L = S.invocation(ns, game, horizon, rounds, tau=tau, certify_after=after)
                row = {k: v for k, v in L.items() if not isinstance(v, list)}
                row.update(part='D', game=game, horizon=horizon, tau=tau, certify_after=after, net=S.net(L),
                           baseline_check_visits=L['checks_run_visits'] + L['checks_skipped_visits'],
                           lifetime_rounds_mean=float(np.mean(L['lifetimes_rounds'])) if L['lifetimes_rounds']
                           else None, alive_rounds_mean=float(np.mean(L['alive_rounds'])) if L['alive_rounds']
                           else None, tightness_mean=float(np.mean(L['tightness'])) if L['tightness'] else None,
                           slack_max=float(max(L['slack'])), wall=time.perf_counter() - t0, load=list(os.getloadavg()))
                rows.append(row)
                print('screen', game, horizon, tau, after, {k: row[k] for k in ('checks_run', 'checks_skipped',
                                                                               'certification_visits', 'net',
                                                                               'bound_violations',
                                                                               'trajectory_mismatches',
                                                                               'decision_violations', 'unsafe')},
                      flush=True)
    rows.append(dict(part='meta', allocator=E.ALLOC.active, process_peak=E.ALLOC.process_peak if E.ALLOC.active
                     else None, load=list(os.getloadavg())))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'ld6.json').write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
