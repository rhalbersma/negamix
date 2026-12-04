# SPDX-License-Identifier: BSL-1.0
"""LD4 margin-family and proximal selection study (note v2 section 6). Seat 1 is the
deterrent seat (bids [0], [1], ...); seat 0 steers. Exact LPs (HiGHS). No training.

1. Game-invariant family P* = {tau : max over X*_1 of M_tau > 1e-9} with per-tau maxima m_tau.
2. Absolute max-min t_abs over P*, relative max-min t_rel (M_tau >= t m_tau), max-sum.
3. Lexicographic: max-min then L1-proximal to the teacher at floor t_abs.
4. Proximal curve: min ||x - x_teacher||_1 s.t. M_tau >= kappa m_tau, kappa in a grid.
5. Anchor stability: proximal selections at kappa = 1/2 for PDCFR+ snapshots.
"""
import argparse, json, sys
from pathlib import Path
from time import perf_counter
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import efg, maxmargin as MM  # noqa: E401,E402
from ld4_certificates import load  # noqa: E402

P = 1


def describe(G, x_p, taus, m, teacher_rows):
    beh = efg.behavioural(G.seats[P], x_p)
    reached = [i for i, par in enumerate(G.seats[P].parent) if x_p[par] > 1e-9 and G.seats[P].actions[i] > 1]
    xs = [None, None]
    xs[P] = x_p
    xs[1 - P] = MM.equilibrium(G, 1 - P)[0]
    rows = {r['tau']: r for r in efg.margins(G, xs) if r['seat'] == P}
    M = np.array([rows[t]['M'] for t in taus])
    return dict(min_margin=float(M.min()), median_margin=float(np.median(M)), zero=int((M <= 1e-9).sum()),
                min_relative=float((M / m).min()), median_relative=float(np.median(M / m)),
                reached=len(reached), pure=int(sum(beh[i].max() > 1 - 1e-9 for i in reached)),
                mean_tv_teacher=float(np.mean([.5 * np.abs(beh[i] - teacher_rows[i]).sum() for i in reached])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('teacher', type=Path)
    ap.add_argument('snapshots', nargs='*', type=Path)
    a = ap.parse_args()
    t0 = perf_counter()
    G = efg.build('ld4')
    rows = load(G, a.teacher)
    xt = efg.realization(G.seats[P], rows[P])
    taus_all = sorted({h[2] for i, hist in enumerate(G.histories[P]) if G.seats[P].actions[i] > 1
                       for h in hist if h[2] != 0})
    single = {}
    for tau in taus_all:
        _, _, mg = MM.program(G, P, [tau], 'single')
        single[tau] = mg[0]
    taus = [t for t in taus_all if single[t] > 1e-9]
    m = np.array([single[t] for t in taus])
    out = dict(pairs=len(taus_all), invariant_family=len(taus),
               m_tau=dict(min=float(m.min()), median=float(np.median(m)), max=float(m.max())))
    teacher_rows_strict = [r['tau'] for r in efg.margins(G, [efg.realization(s, r) for s, r in zip(G.seats, rows)])
                           if r['seat'] == P and r['M'] > 1e-5]
    out['teacher_strict_subset'] = dict(size=len(teacher_rows_strict),
                                        outside_invariant=len(set(teacher_rows_strict) - set(taus)))
    print(json.dumps(out), flush=True)
    sel = {}
    x, v, mg = MM.program(G, P, taus, 'maxmin'); t_abs = -v
    sel['maxmin_abs'] = dict(t=t_abs, **describe(G, x, taus, m, rows[P]))
    x, v, mg = MM.program(G, P, taus, 'maxmin', scales=list(m)); t_rel = -v
    sel['maxmin_rel'] = dict(t=t_rel, **describe(G, x, taus, m, rows[P]))
    x, v, mg = MM.program(G, P, taus, 'sum')
    sel['maxsum'] = dict(sum=-v, **describe(G, x, taus, m, rows[P]))
    x, v, mg = MM.program(G, P, taus, 'l1', floor=t_abs - 1e-9, anchor=xt)
    sel['lex_maxmin_then_proximal'] = dict(l1=v, **describe(G, x, taus, m, rows[P]))
    print(json.dumps(sel), flush=True)
    curve = {}
    for kappa in (0., .25, .5, .75, 1.):
        x, v, mg = MM.program(G, P, taus, 'l1', floor=list(kappa * t_rel * m - 1e-10), anchor=xt)
        curve[kappa] = dict(l1=v, **describe(G, x, taus, m, rows[P])) if x is not None else dict(infeasible=mg)
        print(kappa, json.dumps(curve[kappa]), flush=True)
    stab = {}
    anchors = {p.stem: efg.realization(G.seats[P], load(G, p)[P]) for p in a.snapshots}
    anchors['final'] = xt
    sols = {}
    for name, anc in anchors.items():
        x, v, mg = MM.program(G, P, taus, 'l1', floor=list(.5 * t_rel * m - 1e-10), anchor=anc)
        sols[name] = x
        stab[name] = dict(l1=v)
    names = list(anchors)
    stab['pairs'] = [dict(a=i, b=j, anchor_l1=float(np.abs(anchors[i] - anchors[j]).sum()),
                          selection_l1=float(np.abs(sols[i] - sols[j]).sum()))
                     for k, i in enumerate(names) for j in names[k + 1:]]
    print(json.dumps(stab), flush=True)
    a.output.write_text(json.dumps(dict(summary=out, selections=sel, curve=curve, stability=stab,
                                        seconds=perf_counter() - t0), indent=1) + '\n')


if __name__ == '__main__':
    main()
