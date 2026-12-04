# SPDX-License-Identifier: BSL-1.0
"""LD4 maximum-margin selection versus the PDCFR+ teacher, the LP vertex and proximal balls.

P = the steering sequences that are strictly deterred under the teacher (M > 10 NashConv).
Reports min/median margins over P, Rule 2 tolerances, row purity and distance to the
teacher, for: teacher, LP vertex, max-min, max-sum (the LSS L1 form) and max-min inside
L1 balls around the teacher's realization (proximal compatibility). No training.
"""
import argparse, hashlib, json, sys
from pathlib import Path
from time import perf_counter
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import efg, maxmargin as MM  # noqa: E401,E402
from ld4_certificates import load  # noqa: E402


def profile(G, p, x_p, x_o, taus, teacher_rows, teacher_x):
    x = [None, None]
    x[p], x[1 - p] = x_p, x_o
    rows = {r['tau']: r for r in efg.margins(G, x) if r['seat'] == p}
    M = np.array([rows[t]['M'] for t in taus])
    T = np.array([rows[t]['T'] for t in taus])
    beh = efg.behavioural(G.seats[p], x_p)
    reached = [i for i, par in enumerate(G.seats[p].parent) if x_p[par] > 1e-9 and G.seats[p].actions[i] > 1]
    pure = sum(beh[i].max() > 1 - 1e-9 for i in reached)
    tv = [0.5 * np.abs(beh[i] - teacher_rows[i]).sum() for i in reached]
    return dict(min_margin=float(M.min()), median_margin=float(np.median(M)), zero_margins=int((M <= 1e-9).sum()),
                min_ratio=float((M / np.maximum(T, 1e-300)).min()), median_ratio=float(np.median(M / np.maximum(T, 1e-300))),
                rule2_tolerance_min=float(8 * M.min()), pure_rows=int(pure), reached_rows=len(reached),
                mean_row_tv_to_teacher=float(np.mean(tv)), l1_to_teacher=float(np.abs(x_p - teacher_x).sum()),
                nashconv_part=float(efg.br_value(G, 1 - p, x_p) + (efg.br_value(G, p, x_o))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('teacher', type=Path)
    ap.add_argument('--lp', type=Path, help='equilibrium.npz (policy rows, PDCFR+ row groups)')
    a = ap.parse_args()
    t0 = perf_counter()
    G = efg.build('ld4')
    rows = load(G, a.teacher)
    xt = [efg.realization(s, r) for s, r in zip(G.seats, rows)]
    nc = efg.nashconv(G, xt)
    audit = efg.margins(G, xt)
    report = dict(teacher_sha256=hashlib.sha256(a.teacher.read_bytes()).hexdigest(), teacher_nashconv=nc, seats={})
    for p in (0, 1):
        taus = [r['tau'] for r in audit if r['seat'] == p and r['M'] > 10 * nc]
        x_lp, v = MM.equilibrium(G, p)
        y_lp, _ = MM.equilibrium(G, 1 - p)
        res = dict(strict_pairs=len(taus), value=v)
        res['teacher'] = profile(G, p, xt[p], y_lp, taus, rows[p], xt[p])
        res['lp_vertex'] = profile(G, p, x_lp, y_lp, taus, rows[p], xt[p])
        for obj in ('maxmin', 'sum'):
            x_s, val, _ = MM.select(G, p, taus, obj)
            res[obj] = dict(objective=val, **profile(G, p, x_s, y_lp, taus, rows[p], xt[p]))
        for delta in (0.05, 0.2, 1.0):
            try:
                x_s, val, _ = MM.select(G, p, taus, 'maxmin', anchor=xt[p], delta=delta)
                res[f'maxmin_l1ball_{delta:g}'] = dict(objective=val, **profile(G, p, x_s, y_lp, taus, rows[p], xt[p]))
            except AssertionError as e:
                res[f'maxmin_l1ball_{delta:g}'] = dict(infeasible=str(e))
        report['seats'][p] = res
        print(p, json.dumps(res, default=float)[:1800], flush=True)
    report['seconds'] = perf_counter() - t0
    a.output.write_text(json.dumps(report, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
