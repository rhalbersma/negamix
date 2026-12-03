# SPDX-License-Identifier: BSL-1.0
"""Envelope integration, milestone LP3 (Leduc, horizon d2: eight frontier states, 300 rounds): the three arms on
native search trajectories, and the adversarial regressions. Writes results/native-envelope/lp3.json; `run` is shared
with the LD6 milestone (envelope_ld6.py).

Dynamics (all from the native depth-limited PDCFR+ search, fixed S4 rule):
  held-avg    deployed trunk = PDCFR+ average after each round; a continuation is held while its exact gap at the new
              ranges is <= tau (1e-2), else re-solved (the S4 stored-continuation rule);
  held-avg-5  the same with tau = 5e-2 (continuations held longer);
  held-cur    the trunk current iterate instead of the average (fast-moving ranges);
  resolve     per-decision re-search: every continuation re-solved at every decision.
Per dynamics: certificate construction cost; lifetimes (one decision per outer round, so decisions = strategic
rounds; range changes; ages of caps still alive at the end); reuse/refusal rates; acceptance/rejection (eps = 1e-3);
certification and fallback visits; NET avoided visits (arm (b) minus arm (c) including certification and fallbacks;
the entry-range evaluation is charged to both); the same net when arm (b) reuses the search's own frontier values
(net_integrated); the frontier visits and local regret-row updates of the search dynamics; seconds per arm (single
core, nice 19, load recorded); cap storage; memory: under the #112 counting allocator (LD_PRELOAD, PYTHONMALLOC=malloc)
native live-byte peaks per arm and of the process, otherwise the Python tracemalloc peak of the replay; exact NC and
certificate slack. Variants (one validity condition dropped each, and the joint drop) on held-avg. E: one fixture,
finite runs.
"""

import json
import os
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

import envelope_native as E
from native_search import load

OUT = Path(__file__).resolve().parent.parent/'results'/'native-envelope'
DYNAMICS = dict(held_avg=dict(trunk='average', tau=1e-2), held_avg_5=dict(trunk='average', tau=5e-2),
                held_cur=dict(trunk='current', tau=1e-2), resolve=dict(trunk='average', tau=1e-2, resolve=True))


def run(ns, game, horizon, name, spec, rounds, eps=1e-3, variant='guarded', traj=None):
    s = E.Setting(ns, game, horizon)
    work = []
    traj = traj or list(E.trajectory(ns, game, horizon, rounds, tau=spec['tau'], trunk=spec['trunk'],
                                     resolve=spec.get('resolve', False), work=work))
    store, L = E.CapStore(s), E.Ledger(variant)
    vref, memo = [None, None], {}
    first = None
    nc, slack, snaps = [], [], []
    if not E.ALLOC.active:            # tracemalloc's own bookkeeping would pollute the counting allocator
        tracemalloc.start()
    t0 = time.perf_counter()
    for r, tp, conts, resolved in traj:
        before = L.visits['certification']
        full, exact, vhat, acc, vref = E.certify_decision(s, store, tp, conts, vref, eps, L, variant=variant, memo=memo)
        if first is None:
            first = L.visits['certification'] - before
        nc.append(sum(full))
        slack.append(sum(vhat) - sum(exact))
        snaps.append(dict(L.visits))
    wall = time.perf_counter() - t0
    peak = None
    if not E.ALLOC.active:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    life = np.array(L.lifetimes) if L.lifetimes else np.zeros((0, 3))
    alive = [c['decisions'] for c in store.caps.values()]
    alive_rounds = [len(traj) - c['born'] + 1 for c in store.caps.values()]
    total = L.reused + L.refused + (L.certifications - L.refused)
    n = len(snaps)
    return traj, dict(
        dynamics=name, horizon=horizon, variant=variant, rounds=len(traj), states=len(s.boundary),
        resolves_per_decision=float(np.mean([sum(x[3]) for x in traj])),
        construction_visits=first, certifications=L.certifications, reused=L.reused, refused=L.refused,
        reuse_rate=L.reused/max(1, total),
        # one decision per outer round: lifetimes in decisions are lifetimes in strategic rounds
        lifetime_decisions_mean=float(life[:, 0].mean()) if len(life) else None,
        lifetime_range_changes_mean=float(life[:, 1].mean()) if len(life) else None,
        # at refusal: decisions served (reuses + the certifying decision) and outer rounds alive; they coincide here
        lifetime_decisions_served_mean=float((life[:, 0] + 1).mean()) if len(life) else None,
        lifetime_rounds_mean=float(life[:, 2].mean()) if len(life) else None,
        alive_age_mean=float(np.mean(alive)), alive_age_max=int(max(alive)),
        alive_rounds_mean=float(np.mean(alive_rounds)),
        lifetime_with_alive_mean=float(np.mean(list(life[:, 0]) + alive)),
        accepted=L.accepted, rejected=L.rejected, violations=L.violations, unsafe=L.unsafe,
        visits=L.visits, net_avoided=L.net(), net_integrated=L.net_integrated(),
        search_frontier_visits=int(sum(w for w, _ in work)) if work else None,
        search_rows_updated=int(sum(r for _, r in work)) if work else None,
        seconds=L.seconds, cap_bytes=store.bytes(), python_peak_bytes=peak,
        native_peaks=dict(L.peaks) if E.ALLOC.active else None,
        process_peak=E.ALLOC.process_peak if E.ALLOC.active else None,
        nc_first=nc[0], nc_last=nc[-1], slack_max=float(max(slack)), slack_mean=float(np.mean(slack)),
        windows={f'{a}-{b}': window(snaps, a, b) for a, b in ((0, max(1, n//6)), (n - n//3, n))},
        load=list(os.getloadavg()), wall=wall)


def window(snaps, a, b):
    """Net avoided visits of arm (c) against arm (b) over decisions a..b-1 (cumulative ledger differences)."""
    lo = snaps[a - 1] if a > 0 else dict.fromkeys(snaps[0], 0)
    d = {k: snaps[b - 1][k] - lo[k] for k in lo}
    return dict(exact=d['exact'], certification=d['certification'], fallback=d['fallback'],
                net=d['exact'] - d['envelope'] - d['certification'] - d['fallback'],
                net_integrated=d['exact_trunk'] - d['envelope'] - d['certification'] - d['fallback_trunk'])


def main(rounds=300):
    ns = load()
    rows, trajs = [], {}
    for name, spec in DYNAMICS.items():
        trajs[name], row = run(ns, 'leduc', 'd2', name, spec, rounds)
        rows.append(row)
        print(name, {k: row[k] for k in ('resolves_per_decision', 'reuse_rate', 'refused', 'violations', 'unsafe',
                                         'net_avoided', 'net_integrated', 'lifetime_decisions_mean', 'windows')},
              flush=True)
    for variant in E.VARIANTS[1:] + (E.JOINT,):
        _, row = run(ns, 'leduc', 'd2', 'held_avg', DYNAMICS['held_avg'], rounds, variant=variant,
                     traj=trajs['held_avg'])
        rows.append(row)
        print(variant, row['violations'], row['unsafe'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'lp3.json').write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
