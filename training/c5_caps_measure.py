# SPDX-License-Identifier: BSL-1.0
"""C5 caps on S(4) seed 7 (F3 configuration): certificate storage, construction cost, evaluation cost, acceptance
rate and avoided traversal. Visits are public nodes touched (deterministic); seconds are medians over repeats of a
pure-Python implementation, single-threaded, at nice 19, comparable only to each other."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from c5_caps_native import (NestedCaps, SGame, best_response, decide, envelope, envelope_lp, frontier_values, margins,
                            pubs, reach, trunk)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'c5-caps'
R1, EPS = (0, 1), .002


def timed(fn, repeats=7):
    times, out = [], None
    for _ in range(repeats):
        t0 = perf_counter()
        out = fn()
        times.append(perf_counter() - t0)
    return out, median(times)


def certificates(game, with_w0):
    caps = NestedCaps(game)
    caps.certify(game.sig, pubs(6), with_w0)
    caps.certify(game.sig, pubs(4), with_w0)
    return caps


def measure(game, n=400):
    out = {}
    # storage and construction
    for label, w0 in (('per-type', False), ('envelope', True)):
        caps, sec = timed(lambda: certificates(game, w0), repeats=5)
        r2 = sum(1 for p in caps.caps if len(p) == 4)
        out[f'certificate {label}'] = dict(regions=len(caps.caps), bytes=caps.bytes(), bytes_per_region=caps.bytes()//len(caps.caps),
                                          bytes_R2_only=8*(2 + 3*w0)*r2, construction_visits=caps.visits,
                                          construction_seconds=sec)
    F = 4
    fv, sec_fv = timed(lambda: frontier_values(game, game.sig, F), repeats=5)
    (st, mu), sec_m = timed(lambda: (lambda s: (s, margins(s, F)))(trunk(game, F, fv)), repeats=21)
    out['trunk margins'] = dict(regions=len(mu), bytes_margins=8*len(mu), bytes_trunk_values=8*len(st),
                                construction_visits_given_frontier=sum(2**k for k in range(F + 1)),
                                frontier_value_visits=16*31, construction_seconds_given_frontier=sec_m,
                                frontier_value_seconds=sec_fv)
    # evaluation: F3 decisions (per decision), against a full traversal
    env = certificates(game, True)
    keep = NestedCaps(game)
    keep.caps = {p: c for p, c in env.caps.items() if len(p) == 4 and p[:2] == R1}
    typ = certificates(game, False)
    keep_t = NestedCaps(game)
    keep_t.caps = {p: c for p, c in typ.caps.items() if len(p) == 4 and p[:2] == R1}
    v_old, _, stored = best_response(game, game.sig)
    rng = np.random.default_rng(5)
    changes = []
    for _ in range(n):
        sig2 = dict(game.sig)
        t = rng.uniform(0, 1)
        tgt = rng.uniform(0, 1, 2)
        sig2[R1] = (1 - t)*game.sig[R1] + t*tgt
        changes.append(sig2)
    for label, k in (('per-type', keep_t), ('envelope', keep)):
        res, sec = timed(lambda: [decide(game, s, game.sig, R1, k, stored, v_old, EPS) for s in changes], repeats=3)
        visits = sum(r[1] for r in res)/n
        accept = sum(r[0] <= v_old + EPS for r in res)
        out[f'decision {label}'] = dict(visits_per_decision=visits, seconds_per_decision=sec/n, accepted=accept,
                                        acceptance_rate=accept/n, stored_sibling_values_used=2)
    full, sec = timed(lambda: [best_response(game, s) for s in changes], repeats=3)
    out['full traversal'] = dict(visits_per_decision=sum(r[1] for r in full)/n, seconds_per_decision=sec/n)
    for label in ('per-type', 'envelope'):
        d = out[f'decision {label}']
        d['avoided_visits_per_decision'] = out['full traversal']['visits_per_decision'] - d['visits_per_decision']
        d['avoided_fraction'] = d['avoided_visits_per_decision']/out['full traversal']['visits_per_decision']
        d['speedup_seconds'] = out['full traversal']['seconds_per_decision']/d['seconds_per_decision']
    # one cap evaluation: closed form against the LP form
    c = env.caps[(0, 1, 0, 0)]
    pts = [(np.eye(2)[X], c['kappa'][X]) for X in (0, 1)] + [(c['w0'], c['v0'])]
    w = np.array([.3, .2])
    _, cf = timed(lambda: [envelope(c['kappa'], c['w0'], c['v0'], w) for _ in range(1000)], repeats=5)
    _, lp = timed(lambda: [envelope_lp(pts, w) for _ in range(50)], repeats=3)
    out['cap evaluation'] = dict(closed_form_seconds=cf/1000, lp_seconds=lp/50)
    # break-even: certification visits amortized over decisions
    cert = out['certificate envelope']['construction_visits']
    out['amortization'] = dict(certification_visits=cert,
                               decisions_to_break_even=cert/out['decision envelope']['avoided_visits_per_decision'])
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(OUT/'measurements.json'))
    args = parser.parse_args()
    out = measure(SGame())
    Path(args.output).write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
