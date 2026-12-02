# SPDX-License-Identifier: BSL-1.0
"""Plot measured tabular and frozen-neural Mia convergence."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from mia_units import MBB_PER_CASH_UNIT


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    base = parser.parse_args().directory
    data = rows(base/'tabular.jsonl')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    styles = {'b': '--', 'bh': '-'}
    for idx, method in enumerate(('pinned', 'bottom-up', 'simultaneous', 'depth-first')):
        for schedule, style in styles.items():
            selection = [r for r in data if r['method'] == method and
                         r['schedule'] == schedule and r['rounds'] > 0]
            axes[0].loglog([r['rounds'] for r in selection],
                           [MBB_PER_CASH_UNIT*r['average_exploit'] for r in selection], marker='.',
                           linestyle=style, color=f'C{idx}', label=f'{method}, {schedule.upper()}')
    axes[0].set(xlabel='Strategic rounds per key', ylabel='Exploitability (mBB/hand)',
                title='Tabular realization average')
    axes[0].legend(fontsize=7)
    fits = [r for r in rows(base/'frozen-nnue.jsonl') if r['kind'] == 'fit']
    for seed in (0, 42):
        selection = [r for r in fits if r['seed'] == seed]
        axes[1].semilogy([r['adam_steps'] for r in selection],
                        [MBB_PER_CASH_UNIT*r['contexts']['learned']['exploitability'] for r in selection],
                        marker='.', label=f'Seed {seed}')
    axes[1].set(xlabel='Adam steps', title='Frozen-teacher NNUE, learned beliefs')
    axes[1].legend()
    for ax in axes:
        ax.grid(which='major', alpha=.3)
    fig.savefig(base/'convergence.png', dpi=150)


if __name__ == '__main__':
    main()
