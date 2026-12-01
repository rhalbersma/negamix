"""Render public-history self-play and exact controls. BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt


GAMES = dict(pennies='Matching Pennies', rps='RPS', perturbed='Perturbed RPS',
             kuhn='Kuhn-3', kuhn13='Kuhn-13', leduc='Leduc')


def rows(root, stem):
    folder = root / stem
    if not folder.is_dir():
        folder = root / 'continuation' / stem
    packed = folder / 'trace.jsonl.gz'
    if packed.is_file():
        with gzip.open(packed, 'rt') as stream:
            return [json.loads(line) for line in stream]
    raw = folder / 'trace.jsonl'
    return [json.loads(line) for line in raw.read_text().splitlines()] if raw.is_file() else []


def plot(root, output):
    fig, grid = plt.subplots(2, 3, sharey=True, figsize=(12, 6), layout='constrained')
    for axis, (game, title) in zip(grid.flat, GAMES.items()):
        for seed in (0, 42):
            series = rows(root, f'leduc-more-fit-final-adam-17-{seed}') if game == 'leduc' else []
            series = series or rows(root, f'{game}-adam-17-{seed}')
            for metric, color in [('current', 'tab:orange'), ('average', 'tab:blue'), ('detached', 'tab:green')]:
                axis.semilogy([row['iteration'] for row in series],
                              [max(1e-15, row[metric]) for row in series],
                              color=color, alpha=1 if seed == 0 else .5,
                              label=metric if seed == 0 else None)
        for mode, line in [('tabular', '--'), ('analytic', ':')]:
            series = []
            if game == 'leduc':
                series = rows(root, f'leduc-control-10880-{mode}-17-0')
                series = series or rows(root, f'leduc-final-{mode}-17-0')
            series = series or rows(root, f'{game}-{mode}-17-0')
            axis.semilogy([row['iteration'] for row in series],
                          [max(1e-15, row['average']) for row in series],
                          line, color='.25', label=mode + ' average')
        if game == 'leduc':
            for seed in (0, 42):
                series = rows(root, f'leduc-512-10880-adam-17-{seed}')
                series = series or rows(root, f'leduc-512-fit-adam-17-{seed}')
                series = [row for row in series if row['iteration'] >= 8704]
                if series:
                    axis.semilogy([row['iteration'] for row in series],
                                  [max(1e-15, row['average']) for row in series],
                                  '--', color='purple', alpha=1 if seed == 0 else .5,
                                  label='More Adam steps' if seed == 0 else None)
                    if seed == 0:
                        axis.legend(handles=[axis.lines[-1]], fontsize=7, loc='upper right')
        axis.axhline(.001, color='.6', linestyle='-.', linewidth=.8, label='gate')
        axis.set_title(title)
        axis.set_xlabel('Exact strategic iterations')
        axis.grid(axis='y', alpha=.2)
    for axis in grid[:, 0]:
        axis.set_ylabel('Exploitability (native units)')
    grid[0, 0].legend(fontsize=7, ncol=2, loc='lower left')
    fig.savefig(output, dpi=150)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.root, args.output)


if __name__ == '__main__':
    main()
