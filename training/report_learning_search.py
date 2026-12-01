"""Summaries for the practical-tolerance, allocation and Ivey studies on neural checkpoints.

SPDX-License-Identifier: BSL-1.0.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def jsonl(paths):
    rows = []
    for p in paths:
        try:
            with gzip.open(p, 'rt') as s:
                rows += [json.loads(l) for l in s if l.strip()]
        except EOFError:
            pass
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def tolerance(rows):
    """Practical tolerances on natural neural residuals; points are
    [work, delta(deployed), delta(candidate), certified upper, kind, anchors]."""
    out = {}
    for game in sorted({r['game'] for r in rows}):
        res = {}
        for cfg in dict.fromkeys(r['config'] for r in rows if r['game'] == game):
            sel = [r for r in rows if r['game'] == game and r['config'] == cfg]
            first_useful, settle, after_settle, stop_work, saved, det_bp, det_anchor = [], [], [], [], [], [], []
            raw_vs_dep, type_rise, cond_rise, improved = [], [], [], []
            for r in sel:
                pts, base, eps = r['points'], r['blueprint_delta'], r['eps']
                total = pts[-1][0]
                useful = next((p[0] for p in pts if p[1] < base - 1e-12 - 1e-9*base), None)
                first_useful.append(useful)
                last_change = 0
                for a, b in zip(pts, pts[1:]):
                    if abs(b[1] - a[1]) > 1e-15:
                        last_change = b[0]
                settle.append(last_change)
                after_settle.append((total - last_change)/max(total, 1))
                # Stopping rule: stop once the deployed policy's certified one-sided bound is within the
                # requested tolerance (Q1: good enough), i.e. upper <= eps (eps = 2 tau on phi).
                tau_stop = eps if eps > 0 else 2e-4
                s = next((p[0] for p in pts if p[3] <= tau_stop), None)
                stop_work.append(s)
                saved.append(1 - s/total if s is not None else 0.)
                det_bp.append(max(p[1] for p in pts) - base)
                det_anchor.append(max(p[1] for p in pts) - min(p[1] for p in pts[:1]))
                raw_vs_dep.append((med([p[2] for p in pts]), med([p[1] for p in pts])))
                prior = np.asarray(r['prior'])
                tb, tf = np.asarray(r['types_blueprint']), np.asarray(r['types_final'])
                type_rise.append(float(np.max(tf - tb)))
                cond_rise.append(float(np.max((tf - tb)/np.maximum(prior, 1e-12))))
                improved.append(pts[-1][1] < base - 1e-12 - 1e-9*base)
            res[cfg] = dict(n=len(sel), first_useful_work=med(first_useful), useful=sum(u is not None for u in first_useful),
                            settle_work=med(settle), work_after_settle=med(after_settle),
                            stop_work=med(stop_work), stop_reached=sum(s is not None for s in stop_work),
                            certification_saved=med(saved), max_deterioration=float(max(det_bp)),
                            deteriorated=int(sum(d > 1e-12 for d in det_bp)), improved=int(sum(improved)),
                            raw_median=med([a for a, _ in raw_vs_dep]), deployed_median=med([b for _, b in raw_vs_dep]),
                            max_type_rise=float(max(type_rise)), max_conditional_type_rise=float(max(cond_rise)),
                            blueprint_median=med([r['blueprint_delta'] for r in sel]),
                            final_median=med([r['points'][-1][1] for r in sel]),
                            certification_share=med([1 - (r['work_split'].get('G', 0) + r['work_split'].get('B', 0))
                                                     / max(1, sum(r['work_split'].values())) for r in sel]))
        out[game] = res
    return out


def allocation(rows):
    out = {}
    for key in sorted({(r['game'], 'injected' if r['method'] == 'injected' else 'neural') for r in rows}):
        game, kind = key
        sel = [r for r in rows if r['game'] == game and ('injected' if r['method'] == 'injected' else 'neural') == kind]
        n = sel[0]['histories']
        res = {}
        for pol in ('uniform', 'root', 'recursive', 'oracle'):
            ps = [r for r in sel if r['allocation'] == pol]
            marks = {}
            for b in (4, 16, 64, 256):
                vals = []
                for r in ps:
                    tr = r['trace']
                    pre = [e for w, e, o in tr if w <= 4*n*b]
                    vals.append(pre[-1] if pre else tr[0][1])
                marks[str(b)] = dict(median=med(vals), geo=float(np.exp(np.mean(np.log(np.maximum(vals, 1e-16))))))
            ratio = [r['trace'][-1][1]/max(r['trace'][0][1], 1e-16) for r in ps]
            res[pol] = dict(n=len(ps), at_full_width_equivalents=marks, final_over_blueprint=med(ratio),
                            seconds=med([r['seconds'] for r in ps]))
        out[f'{game}/{kind}'] = dict(blueprint=med([r['trace'][0][1] for r in sel if r['allocation'] == 'uniform']),
                                     policies=res)
    return out


def ivey(rows):
    """Extract the four essential slices of the adversarial payoff surface."""
    out = defaultdict(list)
    for r in rows:
        m = np.array(r['matrix'])
        out[f"{r['game']}/{r['family']}"].append(dict(
            train=r['train'], seat=r['seat'], blueprint_exploit=r['blueprint_exploit'],
            ivey_gap=r['ivey']['approximation_gap'], baseline=float(m[0, 0]),
            nash_search_vs_fixed_ivey=m[0].tolist(), ivey_search_vs_fixed_nash=m[:, 0].tolist(),
            equal_budgets=np.diag(m).tolist(), adaptive_ivey=r['adaptive'],
            ivey_search_sanity=float(np.max(np.abs(m[:, 0] - m[0, 0])))))
    return dict(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tolerance', type=Path)
    parser.add_argument('--allocation', type=Path, nargs='*', default=[])
    parser.add_argument('--ivey', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.tolerance:
        summary['tolerance'] = tolerance(jsonl(sorted(args.tolerance.glob('tol-*.jsonl.gz'))))
    if args.allocation:
        summary['allocation'] = allocation(jsonl([p for d in args.allocation for p in sorted(d.glob('alloc-*.jsonl.gz'))]))
    if args.ivey:
        summary['ivey'] = ivey(jsonl(sorted(args.ivey.glob('ivey-*.jsonl.gz'))))
    (args.output/'learning-search-studies.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
