"""Plot the exact Leduc reproduction controls. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-exact-controls'
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    experiments = [
        (('tabular', 'Tabular ±2'), ('tabular-bound8', 'Tabular ±8'),
         ('neural', 'Neural seed 42'), ('neural-seed7', 'Neural seed 7')),
        (('mmd-damped', 'Damped MMD'), ('mmd-constant', 'Constant MMD'),
         ('mmd-constant-step', 'Constant step'), ('mmd-constant-magnet-weight', 'Constant magnet weight')),
        (('ataraxos', 'Damped PPO'), ('ataraxos-constant-lr', 'Constant LR'),
         ('ataraxos-constant-alpha', 'Constant magnet weight')),
    ]
    for ax, title, arms in zip((axes[0, 0], axes[0, 1], axes[1, 0]),
                               ('R-NaD / NeuRD', 'Tabular MMD', 'Neural regularized PPO'), experiments):
        for name, label in arms:
            with (args.directory / f'{name}.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            x = [int(r.get('step', r.get('iteration'))) for r in rows]
            current = [float(r.get('ivey', r.get('policy_ivey'))) for r in rows]
            average = [float(r.get('average_ivey', r.get('ema_ivey'))) for r in rows]
            line, = ax.plot(x, current, label=label)
            ax.plot(x, average, color=line.get_color(), linestyle='--', alpha=.7)
        ax.set(title=title, xlabel='Update or data pass', ylabel='Exact Ivey (mbb/hand)', yscale='log')
        ax.axhline(10, color='.5', linestyle=':')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=.2)
    ax = axes[1, 1]
    for name, label in [('tabular', 'Tabular R-NaD'), ('neural', 'Neural NeuRD'),
                        ('mmd-damped', 'Damped MMD'), ('ataraxos', 'Damped PPO')]:
        with (args.directory / f'{name}.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        x = [int(r.get('step', r.get('iteration'))) for r in rows]
        y = [float(r.get('nash_loss', r.get('policy_nash_loss'))) for r in rows]
        ax.plot(x, y, label=label)
    ax.set(title='Loss against the Nash reference', xlabel='Update or data pass',
           ylabel='Nash-reference loss (mbb/hand)', yscale='log')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(args.output, metadata={'Date': None})
    if args.output.suffix == '.svg':
        args.output.write_text('\n'.join(line.rstrip() for line in args.output.read_text().splitlines())+'\n')


if __name__ == '__main__':
    main()
