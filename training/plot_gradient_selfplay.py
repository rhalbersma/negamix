"""Generate log-exploitability summaries from archived traces. BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt


def traces(root, game):
    for directory in sorted(root.glob(f'{game}-*')):
        compressed = directory / 'trace.jsonl.gz'
        if compressed.exists():
            with gzip.open(compressed, 'rt') as stream:
                yield directory.name, [json.loads(line) for line in stream]
        elif (directory / 'trace.jsonl').exists():
            yield directory.name, [json.loads(line) for line in (directory / 'trace.jsonl').read_text().splitlines()]


def plot(root, game, output):
    metrics = ('current', 'average', 'detached')
    colors = dict(current='#d55e00', average='#0072b2', detached='#009e73')
    candidates = {name: rows for name, rows in traces(root, game)}
    fig, grid = plt.subplots(2, 2, sharey=True, figsize=(10, 6), layout='constrained')
    floor = 1e-15
    for row_axes, batch in zip(grid, (1, 17)):
        for ax, unit in zip(row_axes, ('iteration', 'seconds')):
            for metric in metrics:
                for seed in (0, 42):
                    label = f'{game}-adam-{batch}-{seed}'
                    if label not in candidates:
                        continue
                    rows = candidates[label]
                    ax.semilogy([row[unit] for row in rows], [max(floor, row[metric]) for row in rows],
                                color=colors[metric], alpha=1 if seed == 0 else .48,
                                label=metric if seed == 0 else None)
            for mode, style in [('tabular', '--'), ('analytic', ':')]:
                label = f'{game}-{mode}-{batch}-0'
                if label in candidates:
                    rows = candidates[label]
                    ax.semilogy([row[unit] for row in rows], [max(floor, row['average']) for row in rows],
                                color='.25', linestyle=style, label=mode + ' average')
            ax.axhline(.001, color='.55', lw=.8, linestyle='-.', label='ladder threshold')
            ax.set_xlabel('Strategic iterations' if unit == 'iteration' else 'Wall time (s)')
            ax.set_title(f'K = {batch}')
            ax.grid(axis='y', alpha=.2)
        row_axes[0].set_ylabel('Exact exploitability (payoff units)')
    grid[0, 0].legend(loc='lower left', ncol=2, fontsize=8)
    fig.suptitle(f'{game}: FP64 Adam and exact predictive DCFR+')
    fig.savefig(output, dpi=150)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('game')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.root, args.game, args.output)


if __name__ == '__main__':
    main()
