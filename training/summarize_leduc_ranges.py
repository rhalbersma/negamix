"""Summarize Leduc range ablations at shared iteration and wall-time horizons. BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import median


def load_trace(run):
    compressed = run / 'trace.jsonl.gz'
    if compressed.exists():
        with gzip.open(compressed, 'rt') as stream:
            return [json.loads(line) for line in stream]
    return [json.loads(line) for line in (run / 'trace.jsonl').read_text().splitlines()]


def summarize(rows):
    end = rows[-1]
    result = {key: end[key] for key in ('iteration', 'fit_steps', 'seconds', 'fit_seconds',
                                        'current', 'average', 'detached')}
    if 'stored_average' in end:
        result['stored_average'] = end['stored_average']
    tail = [row for row in rows if end['iteration'] - 544 < row['iteration'] <= end['iteration']]
    result['tail_max_average'] = max(row['average'] for row in tail)
    for key in ('regret_vs_update', 'realization_average_vs_update', 'average_context_tv'):
        values = [row[key] for row in tail if key in row]
        if values:
            result['median_' + key] = median(values)
    return result


def paired_traces(study, seed):
    live = study / f'leduc-live-{seed}'
    timing_repeat = study / f'leduc-live-{seed}-clean'
    return {
        'live': load_trace(timing_repeat if timing_repeat.exists() else live),
        'fixed': load_trace(study / f'leduc-fixed-{seed}'),
    }


def compare(study):
    result = {}
    for seed in (0, 42):
        pair = paired_traces(study, seed)
        horizon = min(rows[-1]['iteration'] for rows in pair.values())
        budget = min(rows[-1]['seconds'] for rows in pair.values())
        result[str(seed)] = {
            'iteration_budget': horizon,
            'wall_seconds_budget': budget,
            'at_shared_iteration': {
                tag: summarize([row for row in rows if row['iteration'] <= horizon])
                for tag, rows in pair.items()
            },
            'at_shared_wall_time': {
                tag: summarize([row for row in rows if row['seconds'] <= budget])
                for tag, rows in pair.items()
            },
        }
    return result


def plot(study, output):
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, sharey=True, figsize=(10, 6), layout='constrained')
    styles = {'current': '--', 'average': '-', 'detached': ':'}
    for seed, row in zip((0, 42), grid):
        pair = paired_traces(study, seed)
        for key, axis in zip(('iteration', 'seconds'), row):
            for context, traces in pair.items():
                color = 'tab:blue' if context == 'live' else 'tab:orange'
                for metric, style in styles.items():
                    axis.semilogy([entry[key] for entry in traces],
                                  [max(1e-5, 1000 * entry[metric]) for entry in traces],
                                  style, color=color, label=f'{context} {metric}', linewidth=1.1)
            axis.axhline(1., color='.5', lw=.8)
            axis.set_xlabel('Exact strategic iterations' if key == 'iteration' else 'Elapsed seconds')
            axis.set_title(f'Seed {seed}')
            axis.grid(axis='y', alpha=.2)
        row[0].set_ylabel('Exploitability (mBB/hand)')
    grid[0, 0].legend(fontsize=8, ncol=2)
    fig.savefig(output, dpi=150)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.study), indent=2) + '\n')
    if args.plot is not None:
        plot(args.study, args.plot)


if __name__ == '__main__':
    main()
