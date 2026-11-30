"""Plot the integrated learning controls. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-b'
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for name, title, fields in [
        ('deepnash', 'R-NaD / NeuRD', (('ivey', 'average_ivey'), ('nash_loss', 'average_nash_loss'))),
        ('ataraxos', 'Regularized PPO', (('policy_ivey', 'ema_ivey'), ('policy_nash_loss', 'ema_nash_loss'))),
    ]:
        with (args.results / f'{name}.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        steps = [int(row['gradient_updates']) for row in rows]
        for ax, (current, smoothed) in zip(axes, fields):
            line, = ax.plot(steps, [float(row[current]) for row in rows], label=title)
            variant = 'average' if name == 'deepnash' else 'EMA'
            ax.plot(steps, [float(row[smoothed]) for row in rows], '--',
                    color=line.get_color(), label=f'{title} {variant}')
    for ax, y in zip(axes, ('Exact Ivey (mbb/hand)', 'Loss vs. Nash reference (mbb/hand)')):
        ax.set(xlabel='Optimizer updates', ylabel=y, yscale='log')
        ax.grid(axis='y', alpha=.25)
        ax.legend(fontsize=8)
    axes[0].axhline(10, color='.5', linestyle=':')
    figure.savefig(args.output, metadata={'Date': None})
    if args.output.suffix == '.svg':
        args.output.write_text('\n'.join(line.rstrip() for line in args.output.read_text().splitlines())+'\n')


if __name__ == '__main__':
    main()
