"""Summarize pinned move quality separately from complete exploitability. BSL-1.0."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_negamix_nested import lines


TOL = 1e-3  # micro-units for empirical ordering, not a certificate threshold.


def key(row):
    return tuple(row[k] for k in ('game', 'stage', 'optimizer', 'seed', 'kind'))


def subset(rows, game, kind=None):
    return [r for r in rows if r['game']==game and r['stage']=='frozen-final'
            and (kind is None or r['kind']==kind)]


def baseline(rows, output):
    direct = {key(r): r for r in rows if r['method']=='direct'}
    changes = Counter()
    for r in rows:
        if r['loss_micro'] is None or r['method'] in ('direct', 'archived-tabular'):
            continue
        base = direct[key(r)]
        changes['search_records'] += 1
        if r['exploit_micro'] < base['exploit_micro']-TOL:
            changes['lower_global'] += 1
            if r['loss_micro'] > base['loss_micro']+TOL:
                changes['lower_global_higher_root'] += 1
        if r['loss_micro'] < base['loss_micro']-TOL:
            changes['lower_root'] += 1
        if r['loss_micro'] > base['loss_micro']+TOL:
            changes['higher_root'] += 1
    selected = subset(rows, 'leduc')
    summary = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    positive = lambda x: max(x, 1e-7)
    for (loss_ax, global_ax), kind in zip(axes, ('average', 'current')):
        game_rows = [r for r in selected if r['kind']==kind]
        for method in ('direct', 'pr30-root', 'root-implicit', 'nested', 'persistent',
                       'selective', 'archived-further-tabular', 'archived-further-neural'):
            data = [r for r in game_rows if r['method']==method]
            projected = [r for r in data if r['loss_micro'] is not None]
            loss_ax.scatter([max(1e-4,r['seconds']*1e3) for r in projected],
                            [positive(r['loss_micro']) for r in projected],
                            label=method, s=14, alpha=.55)
            start = [r for r in data if r['seconds']>0.]
            global_ax.scatter([r['seconds']*1e3 for r in start],
                              [positive(r['exploit_micro']) for r in start],
                              label=method, s=14, alpha=.55)
            if projected:
                summary.append(dict(kind=kind, method=method, n=len(projected),
                                    median_loss_micro=median(r['loss_micro'] for r in projected),
                                    median_global_micro=median(r['exploit_micro'] for r in projected),
                                    median_ms=median(r['seconds'] for r in projected)*1e3))
        for ax, title in ((loss_ax, 'Pinned root security loss'),
                          (global_ax, 'Complete-policy exploitability')):
            ax.set_title(f'Leduc {kind} · {title}')
            ax.set_xlabel('Application wall time (ms)')
            ax.set_ylabel('Micro-BB/hand')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.grid(alpha=.2)
    axes[0,1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'root-baselines.png', dpi=165)

    axes_fig, (depth_ax, effort_ax) = plt.subplots(1, 2, figsize=(12, 4))
    axes_data = [r for r in selected if r['method']=='pr30-root' and r['kind']=='current']
    for depth in (1, 2, 3, None):
        zs = [r for r in axes_data if r['depth']==depth]
        costs, losses = [], []
        for n in (1, 4, 16, 64):
            samples = [r for r in zs if r['budget']==n]
            costs.append(median(r['seconds'] for r in samples)*1e3)
            losses.append(positive(median(r['loss_micro'] for r in samples)))
        effort_ax.plot((1, 4, 16, 64), losses, 'o-', label='full' if depth is None else str(depth))
        depth_ax.plot(costs, losses, 'o-', label='full' if depth is None else str(depth))
    for ax, label in ((depth_ax, 'Application wall time (ms)'),
                      (effort_ax, 'Strategic iterations per root search')):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(label)
        ax.set_ylabel('Pinned root loss (micro-BB/hand)')
        ax.legend(title='Depth')
    axes_fig.tight_layout()
    axes_fig.savefig(output/'root-depth-effort.png', dpi=165)
    return dict(records=len(rows), scored=sum(r['loss_micro'] is not None for r in rows),
                only_global_training=sum(r['loss_micro'] is None for r in rows),
                max_lp_residual=max(r.get('lp_residual', 0.) for r in rows),
                nash_max=max(r['loss_micro'] for r in rows
                             if r['stage'].startswith('nash')), changes=dict(changes),
                leduc=summary)


def adaptive(rows, output):
    grouped = defaultdict(dict)
    for r in rows:
        grouped[key(r)].setdefault(r['mode'], []).append(r)
    comparison = []
    monotonic = Counter()
    for k, methods in grouped.items():
        direct = methods['direct'][0]
        for mode, data in methods.items():
            ordered = sorted(data, key=lambda r:r['total_effort'])
            for prev, now in zip(ordered, ordered[1:]):
                monotonic[f'{mode}:steps'] += 1
                if now['bound'] > prev['bound']+1e-12:
                    monotonic[f'{mode}:bound_increases'] += 1
                if now['loss_micro'] > prev['loss_micro'] + TOL:
                    monotonic[f'{mode}:actual_increases'] += 1
                if now['loss_micro'] < prev['loss_micro'] - TOL:
                    monotonic[f'{mode}:actual_decreases'] += 1
        for r in methods['adaptive']:
            available = [u for u in methods['uniform-full'] if u['seconds'] <= r['seconds']]
            chosen = max(available, key=lambda x:x['seconds']) if available else direct
            equal = next(u for u in methods['uniform-full'] if u['total_effort']==r['total_effort'])
            comparison.append(dict(
                case=list(k), total=r['total_effort'], seconds=r['seconds'],
                adaptive=r['loss_micro'], uniform_equal_time=chosen['loss_micro'],
                uniform_equal_effort=equal['loss_micro'],
                uniform_time_budget_effort=chosen['total_effort'],
                uniform_last_observed=chosen['total_effort']==methods['uniform-full'][-1]['total_effort']))
    totals = Counter()
    for r in comparison:
        if r['case'][1] != 'frozen-final':
            continue
        d = r['adaptive']-r['uniform_equal_time']
        totals['adaptive_wins' if d < -TOL else 'adaptive_losses' if d > TOL else 'ties'] += 1
        totals['uniform_has_no_completed_checkpoint'] += r['uniform_time_budget_effort']==0
        totals['uniform_trace_ends_at_comparison'] += r['uniform_last_observed']

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    final = subset(rows, 'leduc')
    floor = lambda x: max(x, 1e-7)
    for row_panels, optimizer in zip(axes, ('cfr+', 'dcfr')):
        data = [r for r in final if r['optimizer']==optimizer and r['kind']=='current']
        for mode in ('adaptive', 'uniform-full', 'uniform-one', 'uniform-two'):
            subset_rows = [r for r in data if r['mode']==mode]
            time = [r['seconds']*1e3 for r in subset_rows]
            losses = [floor(r['loss_micro']) for r in subset_rows]
            row_panels[0].plot(time, losses, '.-', label=mode)
            row_panels[1].plot([r['total_effort'] for r in subset_rows], losses, '.-', label=mode)
            if mode in ('adaptive', 'uniform-full'):
                row_panels[2].plot(time, losses, '.-', label=f'{mode} actual')
                row_panels[2].plot(time, [floor(r['bound']*1e6) for r in subset_rows],
                                   '--', label=f'{mode} upper bound')
        for ax, label in zip(row_panels, ('Application wall time (ms)', 'Budgeted iterations',
                                        'Application wall time (ms)')):
            ax.set_xlabel(label)
            ax.set_title(f'Leduc frozen current · {optimizer}')
            ax.set_ylabel('Pinned root loss (micro-BB/hand)')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.grid(alpha=.2)
    for ax in axes[0]:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'root-budget-scaling.png', dpi=165)
    return dict(records=len(rows), paired_cases=len(grouped), monotonicity=dict(monotonic),
                equal_time_frozen_final=dict(totals), comparisons=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=('baseline', 'adaptive'), required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [r for p in sorted(args.raw.glob('*.jsonl.gz')) for r in lines(p)]
    report = baseline if args.experiment=='baseline' else adaptive
    data = report(rows, args.output)
    (args.output/'summary.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()

