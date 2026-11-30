"""Plot the completed plateau diagnostics. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-leduc-plateau'
import matplotlib.pyplot as plt


def series(ax, root, name, label, x, y):
    path = root / f'{name}.csv'
    if not path.is_file():
        return
    with path.open() as stream:
        pairs = [(int(row[x]), float(row[y])) for row in csv.DictReader(stream)
                 if float(row[y]) > 0]
    if pairs:
        ax.plot(*zip(*pairs), label=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    for name, label in [('cfr', 'CFR+'), ('refreshed', 'MMD baseline'),
                        ('fixed', 'Fixed magnet'), ('alternating', 'Alternating MMD'),
                        ('predictor-zero', 'Predictor, no regularization')]:
        series(axes[0], args.results, name, label, 'iteration', 'average_ivey')
    for name, label in [('dense32', 'Dense 32'), ('dense64', 'Dense 64'),
                        ('dense250', 'Deep dense'), ('history64', 'History embedding'),
                        ('structured1m', 'Structured 0.71M'), ('structured-rich1m', 'Structured 1.05M'),
                        ('structured-rich10m', 'Structured 9.95M')]:
        series(axes[1], args.results, name, label, 'epoch', 'ivey')
    for name, label in [('history_logits', 'LP labels'), ('cfr_history', 'CFR+ self-play labels')]:
        series(axes[2], args.results, name, label, 'step', 'ivey')
    for ax, (title, x) in zip(axes, [('Tabular realization averages', 'Update'),
                                      ('Supervised feature models', 'Epoch'),
                                      ('One-hot history policy', 'Optimizer step')]):
        ax.axhline(10, color='0.6', linestyle=':')
        ax.axhline(1, color='0.4', linestyle='--')
        ax.set(title=title, xlabel=x, ylabel='Exact Ivey (mbb/hand)', yscale='log')
        ax.legend(fontsize=8)
        ax.grid(axis='y', which='major', alpha=.25)
    fig.savefig(args.output, metadata={'Date': None})
    if args.output.suffix.lower() == '.svg':
        svg = args.output.read_text()
        args.output.write_text('\n'.join(line.rstrip() for line in svg.splitlines()) + '\n')


if __name__ == '__main__':
    main()
