"""Plot the MMD self-play and projection diagnostics. BSL-1.0."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-projection'
import matplotlib.pyplot as plt


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def line(axis, rows, x, y, label, **style):
    axis.plot([float(r[x]) for r in rows], [float(r[y]) for r in rows], label=label, **style)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = args.data
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    arms = defaultdict(list)
    for row in read(data / 'selfplay.csv'):
        arms[row['arm']].append(row)
    for arm, rows in arms.items():
        line(axes[0, 0], rows, 'epoch', 'ivey', arm)
    axes[0, 0].set(title='Matched sampled self-play', xlabel='100,000-hand epoch')
    projection = [r for r in read(data / 'diagnostic-scan.csv') if r['arm'] == 'joint']
    for y, label in [('before_ivey', 'Before'), ('target_ivey', 'Direct MMD target'),
                     ('projected_ivey', 'After neural projection')]:
        line(axes[0, 1], projection, 'epoch', y, label)
    axes[0, 1].set(title='Integrated arm update decomposition', xlabel='100,000-hand epoch')
    for name, y, label in [('nash', 'ivey', 'Nash fit'),
                           ('nash-fine', 'ivey', 'Fine fit from best Nash checkpoint'),
                           ('fixed', 'ivey', 'Fixed MMD target fit')]:
        line(axes[1, 0], read(data / f'diagnostic-{name}.csv'), 'step', y, label)
    axes[1, 0].set(title='Frozen-label fitting', xlabel='Optimizer update within run')
    tab = read(data / 'diagnostic-tabular-averaged.csv')
    line(axes[1, 1], tab, 'step', 'ivey', 'Tabular current')
    line(axes[1, 1], tab, 'step', 'average_ivey', 'Tabular realization average')
    axes[1, 1].set(title='Repeated exact MMD without projection', xlabel='Tabular update')
    for axis in axes.flat:
        axis.set(yscale='log', ylabel='Exact Ivey (mbb/hand)')
        axis.axhline(10, color='.55', linestyle=':')
        axis.legend(fontsize=8)
        axis.grid(axis='y', alpha=.25)
    fig.savefig(args.output, metadata={'Date': None})
    if args.output.suffix == '.svg':
        args.output.write_text('\n'.join(line.rstrip() for line in args.output.read_text().splitlines()) + '\n')


if __name__ == '__main__':
    main()
