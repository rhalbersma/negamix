"""Plot measured throughput, locality and search scaling. BSL-1.0."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_negamix_nested import lines


def throughput(rows, path):
    checked = defaultdict(dict)
    for r in rows:
        if r['section'] == 'policy':
            key = tuple(r[k] for k in ('game', 'stage', 'seed', 'optimizer', 'phase'))
            checked[key][r['mode']] = r['policy']
    for group in checked.values():
        reference = group['explicit']
        for k, p in group.items():
            if k.startswith(('local-', 'pr36-')):
                np.testing.assert_array_equal(p, reference)
    data = [r for r in rows if r['game']=='leduc' and r.get('stage')=='frozen-final']
    results = {}
    for mode in sorted({r['mode'] for r in data}):
        work = [r for r in data if r['mode']==mode and r['section']=='policy']
        hand = [r for r in data if r['mode']==mode and r['section']=='hand']
        results[mode] = dict(
            milliseconds=1000*median(r['seconds'] for r in work),
            edges=median(r['edges'] for r in work),
            micro=median(r['exploit_micro'] for r in work),
            hand_milliseconds=1000*median(r['seconds'] for r in hand),
            calls=sum(r['direction_lp_calls'] for r in work),
            projected=sum(r['projected_accept'] for r in work))
    profiles = {r['mode']:r['cpu_tottime'] for r in rows
                if r['game']=='leduc' and r['section']=='profile'}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(list(results), [v['milliseconds'] for v in results.values()])
    axes[0].tick_params(axis='x', labelrotation=55)
    axes[0].set_ylabel('Complete pass (median ms)')
    categories = sorted({k for phase in profiles.values() for k in phase})
    bottom = np.zeros(len(profiles))
    for k in categories:
        ys = [v.get(k, 0.)*1000 for v in profiles.values()]
        axes[1].bar(list(profiles), ys, bottom=bottom, label=k.replace('_', ' '))
        bottom += ys
    axes[1].set_ylabel('cProfile exclusive time (ms)')
    axes[1].tick_params(axis='x', labelrotation=40)
    axes[1].legend(fontsize=6, loc='upper left')
    fig.tight_layout()
    fig.savefig(path / 'throughput.png', dpi=160)
    return dict(records=len(rows), paired_cases=len(checked), leduc=results, profile=profiles)


def quality(rows, path):
    figure, axes = plt.subplots(3, 3, figsize=(14, 10))
    for (time_ax, work_ax, hand_ax), name in zip(axes, (
            'leduc-r5-cap2', 'dice-f4-b8', 'board-s5-d4-h3')):
        chosen = [r for r in rows if r['game'] == name]
        for mode in ('explicit', 'implicit'):
            sequence = sorted((r for r in chosen if r['section'] == 'search' and
                               r['mode'] == mode and r['workload'] == 'complete-two'),
                              key=lambda r: r['phase'])
            initial = sequence[0]
            time = (initial['adapter_seconds'] + initial['session_seconds']) * 1000
            seconds = time + np.r_[0., np.cumsum([1000*r['seconds'] for r in sequence])]
            work = np.r_[0, np.cumsum([r['nodes'] for r in sequence])]
            value = [initial['baseline_micro'], *[r['exploit_micro'] for r in sequence]]
            time_ax.plot(seconds, value, 'o-', label=mode)
            work_ax.plot(work, value, 'o-', label=mode, alpha=.7)
        hand = sorted((r for r in chosen if r['section'] == 'hand' and
                       r['mode'] == 'implicit'), key=lambda r: r['trial'])
        budget = [1e3*r['budget_seconds'] for r in hand]
        hand_ax.plot(budget, [r['exploit_micro'] for r in hand], 'o-', label='implicit search')
        hand_ax.plot(budget, [r['train_micro'] for r in hand], 's-', label='further CFR+')
        for ax, label in ((time_ax, 'Complete-policy wall time (ms)'),
                          (work_ax, 'Cumulative optimizer prefix visits'),
                          (hand_ax, 'Online time budget (ms)')):
            ax.set_xlabel(label)
            ax.set_ylabel('Exploitability (micro-units)')
            ax.grid(alpha=.22)
        time_ax.set_title(name)
    for ax in axes[0]:
        ax.legend()
    figure.tight_layout()
    figure.savefig(path / 'quality.png', dpi=160)


def scaling(rows, path):
    results = {}
    for game in sorted({r['game'] for r in rows}):
        records = [r for r in rows if r['game']==game]
        backup = next(r for r in records if r['section']=='cfv')
        root = {}
        for r in records:
            if r['section'] != 'search' or r['workload'] != 'root-two' or r['phase'] != 1:
                continue
            root[r['mode']] = dict(
                milliseconds=r['seconds']*1000, certificate_ms=r['certificate_seconds']*1000,
                prefix_nodes_per_second=r['nodes']/r['generation_seconds']
                if r['generation_seconds'] else 0.,
                generated_edges_per_second=r['edges']/r['seconds'],
                adapter_milliseconds=r['adapter_seconds']*1000,
                retained_session_bytes=r['working_bytes'],
                physical_hits=r['physical_hits'], physical_misses=r['physical_misses'])
        results[game] = dict(histories=backup['histories'],
                             implicit_backup_ms=backup['implicit_seconds']*1000,
                             explicit_backup_ms=backup['explicit_seconds']*1000,
                             implicit_backup_edges_per_second=(
                                 backup['implicit_edges']/backup['implicit_seconds']),
                             explicit_topology_bytes=backup['explicit_topology_bytes'],
                             root=root,
                             hand=[r for r in records if r['section']=='hand'],
                             memory=[r for r in records if r['section']=='memory'])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = dict(leduc='tab:blue', dice='tab:orange', board='tab:green')
    for family, color in colors.items():
        group = [r for name, r in results.items() if name.startswith(family)]
        xs = [r['histories'] for r in group]
        axes[0].scatter(xs, [r['root']['implicit']['milliseconds'] /
                             r['root']['explicit']['milliseconds'] for r in group],
                        color=color, label=family)
        axes[1].scatter(xs, [r['root']['implicit']['adapter_milliseconds'] /
                             r['root']['explicit']['adapter_milliseconds'] for r in group],
                        color=color, label=family)
        axes[2].scatter(xs, [r['implicit_backup_ms']/r['explicit_backup_ms'] for r in group],
                        color=color, label=family)
    for ax, title in zip(axes, ('Cold root-search runtime ratio',
                                'Adapter construction ratio', 'Exact backup runtime ratio')):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Explicit histories')
        ax.set_ylabel('Implicit / explicit')
        ax.set_title(title)
        ax.axhline(1., color='black', linewidth=.6)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path / 'scaling.png', dpi=160)
    quality(rows, path)
    hands = [r for r in rows if r['section']=='hand' and r['mode'] in ('explicit', 'implicit')]
    return dict(records=len(rows), games=results, paired_hands=len(hands),
                search_better_than_training=sum(r['exploit_micro']<r['train_micro']
                                                 for r in hands))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=('throughput', 'scaling'), required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [r for p in sorted(args.raw.glob('*.jsonl.gz')) for r in lines(p)]
    fn = throughput if args.experiment=='throughput' else scaling
    result = fn(rows, args.output)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

