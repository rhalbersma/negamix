"""Reduce the implicit search experiments and plot costs. BSL-1.0."""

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


def key(row):
    return tuple(row[k] for k in ('game', 'optimizer', 'seed', 'stage', 'kind', 'phase'))


def med(rows, field, scale=1.):
    return median(r[field] for r in rows) * scale


def reduce(raw, spectrum):
    dataset = [r for f in sorted(raw.glob(f'*-{spectrum}-policy.jsonl.gz')) for r in lines(f)]
    hands = [r for f in sorted(raw.glob(f'*-{spectrum}-hands.jsonl.gz')) for r in lines(f)]
    grouped = defaultdict(list)
    for r in dataset:
        grouped[key(r)].append(r)
    baseline = 'explicit' if spectrum == 'implicit' else 'lru-0'
    differential = defaultdict(lambda: dict(policy=0., exploit_micro=0., best_response=0.))
    for group in grouped.values():
        reference = next(r for r in group if r['mode'] == baseline)
        for r in group:
            stats = differential[r['mode']]
            stats['policy'] = max(stats['policy'], float(np.max(np.abs(
                np.asarray(r['policy']) - np.asarray(reference['policy'])))))
            stats['exploit_micro'] = max(stats['exploit_micro'],
                                         abs(r['exploit_micro'] - reference['exploit_micro']))
            stats['best_response'] = max(stats['best_response'], max(
                abs(u - v) for u, v in zip(r['br'], reference['br'])))
    measurements = []
    for game, mode in sorted({(r['game'], r['mode']) for r in dataset}):
        rows = [r for r in dataset if r['game'] == game and r['mode'] == mode]
        final = [r for r in rows if r['stage'] == 'frozen-final' and r['kind'] == 'average']
        phases = [[r for r in final if r['phase'] == phase] for phase in (1, 2)]
        online = [h for h in hands if h['game'] == game and h['mode'] == mode]
        decisions = [d for h in online for d in h['decisions']]
        caches = [r['cache'] for r in final if r['cache']]
        counts = {k: sum(c[k] for c in caches) for k in caches[0]} if caches else {}
        measurements.append(dict(
            game=game, mode=mode, cases=len(rows), final_average=len(phases[0]),
            exploit_micro=med(phases[1], 'exploit_micro'), adapter_ms=rows[0]['load']['seconds']*1e3,
            cold_ms=med(phases[0], 'complete_seconds', 1e3),
            warm_ms=med(phases[1], 'update_seconds', 1e3),
            decision_ms=med(decisions, 'seconds', 1e3), hand_ms=med(online, 'seconds', 1e3),
            online_first_ms=median(h['seconds'] + h['setup_seconds'] + h['adapter_seconds']
                                   for h in online if h['hand']==0)*1e3,
            static=rows[0]['load'], cache=counts,
            final_hand_cache_bytes=int(med(online, 'cache_retained_bytes')),
            retained_work_bytes=int(med(phases[1], 'working_array_bytes')),
            optimizer_array_bytes=int(med(phases[1], 'optimizer_array_bytes')),
            max_cache_bytes=max(r['cache_retained_bytes'] for r in rows),
            cold_successors=None if mode=='explicit' else med(phases[0], 'generated_edges'),
            warm_successors=None if mode=='explicit' else med(phases[1], 'generated_edges'),
            hand_successors=None if mode=='explicit' else med(online, 'generated_edges')))
    traced = [json.loads(row) for f in sorted(raw.glob(f'*-{spectrum}-memory.jsonl'))
              for row in f.read_text().splitlines()]
    result = dict(series=measurements, complete_records=len(dataset), hand_records=len(hands),
                  exact_nash_records=sum(r['stage'].startswith('nash') for r in dataset),
                  nash_max_micro=max(r['exploit_micro'] for r in dataset
                                     if r['stage'].startswith('nash')),
                  best_response_rise=max(max(r['br_change']) for r in dataset),
                  differential=dict(differential), traced_memory=traced)
    if spectrum=='implicit':
        checks = lines(raw / 'differential.jsonl.gz')
        errors = ('cfv', 'profile', 'br', 'map', 'reach', 'caps', 'certified', 'policy')
        result['independent_differential'] = dict(
            records=len(checks), certificates=sum(r.get('certificates', 0) for r in checks),
            **{field: max(r.get(field, 0.) for r in checks) for field in errors})
    if spectrum=='cache':
        controls = defaultdict(list)
        for r in lines(raw / 'locality.jsonl.gz'):
            if r['trial'] > 0:
                controls[(r['workload'], r['capacity'])].append(r)
        result['locality'] = [
            dict(workload=workload, capacity=capacity, n=len(rows),
                 median_ms=med(rows, 'seconds', 1e3), median_edges=med(rows, 'edges'),
                 hits=sum(r['hits'] for r in rows), misses=sum(r['misses'] for r in rows),
                 high_water=max(r['high_water'] for r in rows))
            for (workload, capacity), rows in sorted(controls.items())]
    return result


def plot(result, spectrum, file):
    series = [r for r in result['series'] if r['game'] in ('kuhn', 'leduc')]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for ax, game in zip(axes, ('kuhn', 'leduc')):
        group = [r for r in series if r['game'] == game]
        if spectrum == 'implicit':
            labels = [r['mode'].replace('implicit-', '') for r in group]
            values = np.arange(len(group))
            for k, (title, field) in enumerate((('Cold complete policy', 'cold_ms'),
                    ('Warm complete policy pass', 'warm_ms'), ('Online hand', 'hand_ms'))):
                ax.bar(values + (k-1)*.25, [r[field] for r in group], .24, label=title)
            ax.set_xticks(values, labels, rotation=25, ha='right')
        else:
            for replacement in ('lru', 'fifo'):
                points = [r for r in group if r['mode'].startswith(replacement)]
                points.sort(key=lambda r: int(r['mode'].split('-')[1]))
                xs = [int(r['mode'].split('-')[1])/1024 for r in points]
                ax.plot(xs, [r['warm_ms'] for r in points], 'o-', label=f'{replacement.upper()} complete')
                ax.plot(xs, [r['hand_ms'] for r in points], 'x--', label=f'{replacement.upper()} hand')
            ax.set_xlabel('Disposable cache capacity (KiB)')
        ax.set_title(game.capitalize())
        ax.set_yscale('log')
        ax.set_ylabel('Median wall time (ms)')
        ax.grid(axis='y', alpha=.25)
    axes[0].legend(fontsize=8, loc='best')
    figure.tight_layout()
    figure.savefig(file, dpi=170)


def plot_locality(result, file):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    workloads = [('complete-pass', 'Complete policy'),
                 ('hands', 'Sampled hand'), ('repeat-boundary', 'Repeated local boundary')]
    for ax, (name, title) in zip(axes, workloads):
        rows = [r for r in result['locality'] if r['workload'] == name]
        ax.plot([r['capacity']/1024 for r in rows], [r['median_ms'] for r in rows], 'o-')
        ax.set_title(title)
        ax.set_xlabel('Capacity (KiB)')
        ax.set_ylabel('Median warm time (ms)')
        ax.grid(alpha=.25)
    figure.tight_layout()
    figure.savefig(file, dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--experiment', choices=('implicit', 'cache'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = reduce(args.raw, args.experiment)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    plot(result, args.experiment, args.output / 'cost.png')
    if args.experiment=='cache':
        plot_locality(result, args.output / 'locality.png')


if __name__ == '__main__':
    main()

