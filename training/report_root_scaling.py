"""Summaries and plots for root-policy test-time scaling. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'leduc')
ANYTIME = ('follow', 'certified', 'challenger', 'directed', 'follow-evict-each', 'follow-evict-doubling',
           'follow-depth2', 'follow-deepening')
TOL = 1e-12


def load(runs):
    rows = []
    for path in sorted(Path(runs).rglob('*-scaling.jsonl.gz')):
        with gzip.open(path, 'rt') as s:
            rows += [json.loads(line) for line in s]
    return rows


def group(r):
    return 'converged' if r['stage'] == 'frozen-final' else 'earlier'


def anytime(rows):
    out = {}
    for g in GAMES:
        for grp in ('earlier', 'converged'):
            res = {}
            for m in ANYTIME:
                sel = [r for r in rows if r['game'] == g and group(r) == grp and r['method'] == m]
                if not sel:
                    continue
                budgets = sorted({t['budget'] for r in sel for t in r['trace']})
                curve = []
                for b in budgets:
                    pts = [(r['blueprint_delta'], next((t for t in r['trace'] if t['budget'] == b), None))
                           for r in sel]
                    pts = [(base, t) for base, t in pts if t is not None]
                    curve.append(dict(
                        budget=b, n=len(pts),
                        median_delta=float(np.median([t['delta'] for _, t in pts])),
                        degraded=float(np.mean([t['delta'] > base + TOL + 1e-9*abs(base) for base, t in pts])),
                        improved=float(np.mean([t['delta'] < base - TOL - 1e-9*abs(base) for base, t in pts])),
                        median_upper=float(np.median([t['upper'] for _, t in pts]))))
                res[m] = curve
            if res:
                out[f'{g}/{grp}'] = res
    return out


def matched(rows):
    """Paired comparison of certified controllers against uniform follow at equal budgets."""
    out = {}
    key = lambda r: (r['game'], r['optimizer'], r['seed'], r['stage'], r['kind'])
    follow = {key(r): r for r in rows if r['method'] == 'follow'}
    for g in GAMES:
        for m in ('certified', 'challenger', 'directed'):
            res = defaultdict(list)
            for r in rows:
                if r['game'] != g or r['method'] != m or key(r) not in follow:
                    continue
                f = {t['budget']: t for t in follow[key(r)]['trace']}
                for t in r['trace']:
                    if t['budget'] in f:
                        a, b = t['delta'], f[t['budget']]['delta']
                        res[t['budget']].append((a <= b + TOL + 1e-9*abs(b), a < b - TOL - 1e-9*abs(b)))
            if res:
                out[f'{g}/{m}'] = [dict(budget=b, n=len(v), no_worse=float(np.mean([x[0] for x in v])),
                                        better=float(np.mean([x[1] for x in v])))
                                   for b, v in sorted(res.items())]
    return out


def oneshot(rows):
    out = {}
    for g in GAMES:
        for grp in ('earlier', 'converged'):
            sel = [r for r in rows if r['game'] == g and group(r) == grp and r['method'] == 'oneshot']
            if not sel:
                continue
            res = {}
            for d in sorted({r['depth'] for r in sel}):
                res[str(d)] = [dict(iterations=it,
                                    median_delta=float(np.median([r['delta'] for r in sel
                                                                  if r['depth'] == d and r['iterations'] == it])),
                                    degraded=float(np.mean([r['delta'] > r['blueprint_delta'] + TOL
                                                            + 1e-9*abs(r['blueprint_delta'])
                                                            for r in sel if r['depth'] == d and r['iterations'] == it])),
                                    median_work=float(np.median([r['work'] for r in sel
                                                                 if r['depth'] == d and r['iterations'] == it])))
                               for it in sorted({r['iterations'] for r in sel})]
            res['blueprint_median'] = float(np.median([r['blueprint_delta'] for r in sel if r['depth'] == sel[0]['depth']
                                                       and r['iterations'] == 1]))
            out[f'{g}/{grp}'] = res
    return out


def nested(rows):
    out = {}
    for g in GAMES:
        sel = {m: [r for r in rows if r['game'] == g and r['method'] == m] for m in ('nested-plain', 'nested-requests')}
        if not sel['nested-plain']:
            continue
        key = lambda r: (r['optimizer'], r['seed'], r['stage'], r['kind'])
        plain = {key(r): r for r in sel['nested-plain']}
        pairs = [(r, plain[key(r)]) for r in sel['nested-requests'] if key(r) in plain]
        out[g] = dict(n=len(pairs), cutoffs=int(sum(r['cutoffs'] for r, _ in pairs)),
                      final_delta_requests=float(np.median([r['trace'][-1]['delta'] for r, _ in pairs])),
                      final_delta_plain=float(np.median([p['trace'][-1]['delta'] for _, p in pairs])),
                      final_upper_requests=float(np.median([r['trace'][-1]['upper'] for r, _ in pairs])),
                      final_upper_plain=float(np.median([p['trace'][-1]['upper'] for _, p in pairs])),
                      seconds_requests=float(np.median([r['seconds'] for r, _ in pairs])),
                      seconds_plain=float(np.median([p['seconds'] for _, p in pairs])),
                      degraded=int(sum(r['trace'][-1]['delta'] > r['blueprint_delta'] + 1e-9 for r, _ in pairs)))
    return out


def decisions(runs):
    out = {}
    for path in sorted(Path(runs).glob('*-decide.jsonl.gz')):
        with gzip.open(path, 'rt') as s:
            rows = [json.loads(l) for l in s.read().split('\n') if l]
        g = rows[0]['game']
        res = {}
        for eps in sorted({r['epsilon'] for r in rows}, reverse=True):
            for m in ('zero', 'uniform', 'pinned', 'directed'):
                sel = [r for r in rows if r['epsilon'] == eps and r['method'] == m]
                dec = [r for r in sel if r['verdict'] != 'unresolved']
                res[f'{eps:g}/{m}'] = dict(n=len(sel), decided=len(dec),
                                           accept=sum(r['verdict'] == 'accept' for r in sel),
                                           reject=sum(r['verdict'] == 'reject' for r in sel),
                                           median_work_decided=float(np.median([r['work'] for r in dec])) if dec else None,
                                           wrong=sum(r['verdict'] != 'unresolved' and
                                                     (r['verdict'] == 'accept') != (r['delta'] <= r['epsilon'])
                                                     for r in sel))
        out[g] = res
    return out


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = {'follow': ('C0', '-'), 'certified': ('C1', '--'), 'challenger': ('C2', '-'),
              'directed': ('C3', ':'), 'follow-evict-each': ('C7', '-.'), 'follow-evict-doubling': ('C8', '-.'),
              'follow-depth2': ('C4', '--'), 'follow-deepening': ('C5', ':')}
    keys = [k for k in ('kuhn/earlier', 'kuhn/converged', 'leduc/earlier', 'leduc/converged')
            if k in summary['anytime']]
    fig, axes = plt.subplots(2, len(keys), figsize=(4.2*len(keys), 7.5), squeeze=False)
    for col, k in enumerate(keys):
        for m, curve in summary['anytime'][k].items():
            c, ls = styles[m]
            x = [p['budget'] for p in curve]
            axes[0, col].plot(x, [max(p['median_delta'], 1e-12) for p in curve], ls, color=c, marker='o', ms=3,
                              label=m)
            axes[1, col].plot(x, [p['degraded'] for p in curve], ls, color=c, marker='o', ms=3, label=m)
        base = summary['oneshot'].get(k, {}).get('blueprint_median')
        if base:
            axes[0, col].axhline(base, color='k', lw=.8, alpha=.6)
        axes[0, col].set_xscale('log'); axes[0, col].set_yscale('log')
        axes[1, col].set_xscale('log')
        axes[0, col].set_title(k.replace('/', ', '))
        axes[1, col].set_xlabel('charged work (history and coefficient visits)')
        axes[0, col].set_ylabel('median actual Δ(deployed root)')
        axes[1, col].set_ylabel('fraction worse than blueprint')
        for ax in axes[:, col]:
            ax.grid(alpha=.3, which='both')
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output/'root-scaling.png', dpi=150)
    plt.close(fig)

    keys = [k for k in ('kuhn/earlier', 'kuhn/converged', 'leduc/earlier', 'leduc/converged')
            if k in summary['oneshot']]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2*len(keys), 3.8), squeeze=False)
    for col, k in enumerate(keys):
        res = summary['oneshot'][k]
        for d, curve in res.items():
            if d == 'blueprint_median':
                continue
            axes[0, col].plot([p['median_work'] for p in curve], [max(p['median_delta'], 1e-12) for p in curve],
                              marker='o', ms=3, label='full depth' if d == '-1' else f'depth {d}')
        axes[0, col].axhline(res['blueprint_median'], color='k', lw=.8, alpha=.6, label='blueprint')
        axes[0, col].set_xscale('log'); axes[0, col].set_yscale('log')
        axes[0, col].set_title(k.replace('/', ', ') + ': one-shot search')
        axes[0, col].set_xlabel('work (1 to 1024 iterations)')
        axes[0, col].set_ylabel('median actual Δ(root)')
        axes[0, col].grid(alpha=.3, which='both')
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'oneshot-grid.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs)
    summary = dict(anytime=anytime(rows), matched=matched(rows), oneshot=oneshot(rows), nested=nested(rows),
                   decisions=decisions(args.runs))
    rel = args.runs/'relevance.json'
    if rel.exists():
        summary['relevance'] = json.loads(rel.read_text())
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1))
    plot(summary, args.output)


if __name__ == '__main__':
    main()
