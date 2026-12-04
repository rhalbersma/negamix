# SPDX-License-Identifier: BSL-1.0
"""LD4 directional and recursive certificate fixture (note sections A-C). No training.

Anchor: the archived PDCFR+ C-E teacher (hash-pinned; mapped by (observation, die)).
Candidates: coordinated rare-state deviations, dense row noise, and improvements of a
degraded anchor. For each (anchor, candidate) pair the fixture reports

  exact        BR_o(x') - BR_o(x)
  directional  the signed difference DP with anchor gaps (must equal exact)
  blind        the same DP with all gaps set to zero (margin-blind)
  W1           Lemma W1 (#150), one seat
  depth k      the difference DP truncated at public depth k, frontier bound
               D_J <= S_J (evaluator-free movement bound) or D_J + eta S_J (noisy evaluator)
  absolute     candidate BR upper bounds at depth k with coupled (exploiter-infoset)
               frontier values versus decoupled (per-history) frontier values

and a selective-expansion study comparing allocation rules.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certify as C  # noqa: E402
import efg  # noqa: E402

FACES = 4


def public_states():
    out = []

    def walk(public):
        out.append(public)
        for bid in range(public[-1] + 1 if public else 1, 2 * FACES + 1):
            walk(public + (bid,))
    walk(())
    return out


def load(G, path):
    z = np.load(path)
    pub = public_states()
    rows = [[None] * len(s.parent) for s in G.seats]
    for r, (obs, die) in enumerate(z['groups']):
        bids = tuple(b - 1 for b in pub[obs])
        p = len(bids) % 2
        i = G.seats[p].keys[(bids, int(die))]
        rows[p][i] = np.array(z['deployed'][r, :G.seats[p].actions[i]], dtype=float)
    return rows


def movement(G, p, x, xc):
    """S_J: sum over terminals below exploiter infoset J of chance * |delta pi_p| * |u|."""
    o = 1 - p
    seat = G.seats[o]
    S = np.zeros(seat.sequences)
    for z in G.terminals:
        s_p, s_o = (z[0], z[1]) if p == 0 else (z[1], z[0])
        S[s_o] += z[2] * abs(xc[s_p] - x[s_p]) * abs(z[3])
    SJ = np.zeros(len(seat.parent))
    for i in range(len(seat.parent) - 1, -1, -1):
        f, k = seat.first[i], seat.actions[i]
        SJ[i] = S[f:f + k].sum()
        S[seat.parent[i]] += SJ[i]
    return SJ


def evaluate(G, p, rows_a, rows_c, depths=(1, 2, 3, 4), etas=(0., .1)):
    o = 1 - p
    xa = efg.realization(G.seats[p], rows_a)
    xc = efg.realization(G.seats[p], rows_c)
    an = C.anchor(G, p, xa)
    cand = C.anchor(G, p, xc)
    seat = an['seat']
    exact = cand['Q'][0] - an['Q'][0]
    dq = cand['q'] - an['q']
    directional = C.difference_dp(seat, dq, an['g'])
    blind = C.difference_dp(seat, dq, np.zeros_like(an['g']))
    w1 = C.w1_bound(G, p, rows_a, rows_c, xa)
    D_exact = C.infoset_values(seat, cand['Q']) - C.infoset_values(seat, an['Q'])
    SJ = movement(G, p, xa, xc)
    assert np.all(D_exact <= SJ + 1e-12) and np.all(-D_exact <= SJ + 1e-12)
    out = dict(exact=exact, directional=directional, blind=blind, w1=w1, depth={})
    W_c = C.infoset_values(seat, cand['Q'])
    W_dec = C.decoupled_values(G, p, xc, rows_c)
    for k in depths:
        fr = C.depth_frontier(G, o, k)
        row = dict(frontier=len(fr),
                   movement=C.difference_dp(seat, dq, an['g'], {j: SJ[j] for j in fr}))
        for eta in etas:
            row[f'eta_{eta:g}'] = C.difference_dp(seat, dq, an['g'], {j: D_exact[j] + eta * SJ[j] for j in fr})
        # absolute candidate BR upper bounds: coupled vs decoupled frontier values
        zero = np.zeros_like(cand['g'])
        q = cand['q']
        row['abs_coupled'] = _abs(seat, q, {j: W_c[j] for j in fr})
        row['abs_decoupled'] = _abs(seat, q, {j: W_dec[j] for j in fr})
        del zero
        out['depth'][k] = row
    out['abs_exact'] = cand['Q'][0]
    return out, (seat, dq, an['g'], D_exact, SJ)


def _abs(seat, q, frontier):
    """Absolute max-DP with frontier infoset values (an upper bound when they are)."""
    skip = C._below(seat, frontier)
    Q = np.array(q, dtype=float)
    for i in range(len(seat.parent) - 1, -1, -1):
        if i in skip:
            continue
        v = frontier[i] if i in frontier else Q[seat.first[i]:seat.first[i] + seat.actions[i]].max()
        Q[seat.parent[i]] += v
    return Q[0]


def expansion(seat, dq, g, D_exact, SJ, exact, rule, tol, rng, budget=600):
    """Start from the root-level frontier with evaluator-free bounds S_J; expand one
    exploiter infoset at a time until the root bound is within tol of exact."""
    frontier = {i: SJ[i] for i in range(len(seat.parent)) if seat.parent[i] == 0}
    trace = []
    for step in range(budget + 1):
        bound, _, choice, skip = C.difference_dp(seat, dq, g, frontier, record=True)
        trace.append(bound)
        if bound <= exact + tol or not frontier:
            return step, trace
        infl = C.influence(seat, choice, skip, frontier)
        live = list(frontier)
        if rule == 'influence_width':
            key = {j: infl[j] * (frontier[j] + SJ[j]) for j in live}   # width of [-S_J, bound]
        elif rule == 'width':
            key = {j: frontier[j] + SJ[j] for j in live}
        elif rule == 'breadth':
            key = {j: -len(seat.public[j]) + 1e-9 * SJ[j] for j in live}
        else:
            key = {j: rng.random() for j in live}
        j = max(live, key=lambda t: key[t])
        del frontier[j]
        f, k = seat.first[j], seat.actions[j]
        for s in range(f, f + k):
            for child in seat.children[s]:
                frontier[child] = SJ[child]
    return None, trace


def candidates(G, p, rows):
    rng = np.random.default_rng(12345)
    out = []
    obs1 = G.seats[p].keys.get(((0,), 0))
    if p == 1:
        combo = (2, 3, 0, 1)                    # #150 ld4_public_worst witness at observation 1
        for alpha in (.005, .01, .02, .05, .1, .3, 1.):
            rc = [r.copy() for r in rows]
            for die, a in enumerate(combo):
                i = G.seats[p].keys[((0,), die)]
                rc[i] = (1 - alpha) * rows[i] + alpha * np.eye(len(rows[i]))[a]
            out.append((f'rare_obs1_alpha{alpha:g}', rows, rc))
    del obs1
    noise = [rng.dirichlet(np.ones(len(r))) for r in rows]
    for eps in (1e-4, 1e-3, 1e-2):
        rc = [(1 - eps) * r + eps * n for r, n in zip(rows, noise)]
        out.append((f'noise_eps{eps:g}', rows, rc))
    degraded = [.95 * r + .05 * n for r, n in zip(rows, noise)]
    for back in (.25, .5, 1.):
        rc = [(1 - back) * d + back * r for d, r in zip(degraded, rows)]
        out.append((f'improve_from_noise05_back{back:g}', degraded, rc))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('teacher', type=Path, help='pdcfr+/final.npz from claude/calibration-ld4')
    parser.add_argument('--tol', type=float, default=1e-4)
    args = parser.parse_args()
    t0 = perf_counter()
    G = efg.build('ld4')
    rows_all = load(G, args.teacher)
    report = dict(teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest(), tol=args.tol, seats={})
    for p in (0, 1):
        res = {}
        for name, ra, rc in candidates(G, p, rows_all[p]):
            out, pack = evaluate(G, p, ra, rc)
            assert abs(out['exact'] - out['directional']) < 1e-12, (name, out)
            for k, row in out['depth'].items():
                for key in ('movement', 'eta_0', 'eta_0.1'):
                    assert row[key] >= out['exact'] - 1e-12, (name, k, key)
                assert abs(row['eta_0'] - out['exact']) < 1e-12
                assert row['abs_coupled'] <= row['abs_decoupled'] + 1e-12
                assert abs(row['abs_coupled'] - out['abs_exact']) < 1e-12
            exp = {}
            for rule in ('influence_width', 'width', 'breadth', 'random'):
                steps, trace = expansion(*pack, out['exact'], rule, args.tol, random.Random(7))
                assert all(b >= out['exact'] - 1e-12 for b in trace)
                assert all(b2 <= b1 + 1e-12 for b1, b2 in zip(trace, trace[1:])), (name, rule)
                exp[rule] = dict(expansions=steps, first=trace[0], last=trace[-1])
            out['expansion'] = exp
            res[name] = out
            print(p, name, json.dumps({k: (v if not isinstance(v, dict) else '...') for k, v in out.items()}),
                  json.dumps({r: e['expansions'] for r, e in exp.items()}), flush=True)
        report['seats'][p] = res
    report['seconds'] = perf_counter() - t0
    args.output.write_text(json.dumps(report, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
