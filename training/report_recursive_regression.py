"""Summarize measured recursive ladder runs. SPDX-License-Identifier: BSL-1.0."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


GAMES = {'pennies': 'Matching Pennies', 'rps': 'Rock–Paper–Scissors',
         'perturbed': 'Perturbed RPS', 'kuhn': 'Kuhn', 'leduc': 'Standard Leduc'}


def report(source, output):
    trials = [json.loads(p.read_text()) for p in sorted(source.glob('*/result.json'))]
    if not trials:
        raise ValueError(f'No completed runs in {source}')
    output.mkdir(parents=True, exist_ok=True)
    identity = ('game', 'optimizer', 'neural', 'seed')
    summaries = [trial['summary'] for trial in trials]
    fields = list(dict.fromkeys(key for summary in summaries for key in summary))
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(summaries)
    with gzip.open(output / 'trajectories.csv.gz', 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, [*identity, *trials[0]['checkpoints'][0]])
        writer.writeheader()
        for trial in trials:
            key = {name: trial['summary'][name] for name in identity}
            writer.writerows({**key, **row} for row in trial['checkpoints'])

    figure, grid = plt.subplots(len(GAMES), 2, figsize=(11, 12), layout='constrained')
    styles = {('cfr+', False): ('#246994', '--'), ('cfr+', True): ('#246994', '-'),
              ('dcfr', False): ('#a34a24', '--'), ('dcfr', True): ('#a34a24', '-')}
    for row, (game, title) in enumerate(GAMES.items()):
        selected = [trial for trial in trials if trial['summary']['game'] == game]
        for ax, metric in zip(grid[row], ('current', 'average')):
            for trial in selected:
                summary = trial['summary']
                steps = np.array([point['step'] for point in trial['checkpoints']])
                values = np.array([point[metric] for point in trial['checkpoints']])
                color, linestyle = styles[summary['optimizer'], summary['neural']]
                valid = (steps > 0) & (values > 0)
                ax.loglog(steps[valid], values[valid], color=color, linestyle=linestyle,
                          linewidth=.8, alpha=.72, rasterized=True)
            ax.axhline(1, color='black', linewidth=.7, linestyle=':')
            ax.set_title(f'{title} · {metric}')
            ax.set_ylabel('Half NashConv (micro-units)')
            ax.grid(alpha=.15)
    for ax in grid[-1]:
        ax.set_xlabel('Alternating iterations')
    handles = [
        plt.Line2D([0], [0], color=color, linestyle=line,
                   label=f"{algorithm.upper()} {'neural' if neural else 'tabular'}")
        for (algorithm, neural), (color, line) in styles.items()
    ]
    figure.legend(handles=handles, loc='outside upper center', ncol=4, frameon=False)
    figure.savefig(output / 'convergence.pdf', dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.source, args.output)
