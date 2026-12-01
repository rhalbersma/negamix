"""Plot exact best-response exploitability from saved quadrant traces. BSL-1.0."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from four_quadrant_cfr import GAMES
from quadrant_matrix import MILLI, MICRO, read_trace


TITLES = ('Matching Pennies', 'RPS', 'RPS*', 'Kuhn-3', 'Kuhn-13', 'Leduc')
COLORS = {'q1': '#374151', 'q2': '#6b7280', 'q3': '#0966b4', 'q4': '#ad321c',
          'q3-joint': '#137c79', 'q4-joint': '#ad6c14',
          'q3-512': '#623d9a', 'q4-512': '#b5417f'}


def plot(root, path, horizontal):
    fig, grid = plt.subplots(2, 3, figsize=(12.2, 7.3), layout='constrained')
    handles = {}
    for ax, game, title in zip(grid.flat, GAMES, TITLES, strict=True):
        for section in COLORS:
            for trace in sorted((root / section).glob(f'{game}*/trace.jsonl*')):
                if trace.parent.name.split('-')[0] != game:
                    continue
                rows = read_trace(trace)
                if section.endswith('-512'):
                    rows = [row for row in rows if row['rounds'] >= 2176]
                seed42 = trace.parent.name.endswith('-42')
                y = np.maximum(1e-12, [row['deployed'] for row in rows]) * 1e6
                x = [row[horizontal] for row in rows]
                indices = np.flatnonzero(np.asarray(x) > 0)
                line, = ax.loglog(np.asarray(x)[indices], y[indices], color=COLORS[section],
                                  ls='--' if seed42 or section == 'q2' else '-',
                                  alpha=.75 if seed42 else .88, lw=1.1)
                handles.setdefault(section, line)
        ax.axhline((MILLI if game == 'leduc' else MICRO) * 1e6, color='#5c904a',
                   lw=1., ls=':', label='Neural gate')
        if game == 'leduc':
            ax.axhline(MICRO * 1e6, color='#85858f', lw=1., ls=':')
        ax.set_title(title, loc='left', fontweight='semibold')
        ax.set(xlabel={'rounds': 'Strategic rounds', 'seconds': 'Elapsed seconds'}[horizontal],
               ylabel='Deployed exploitability (µBB/hand)' if game == 'leduc'
               else 'Deployed exploitability (×10⁻⁶ native units)')
        ax.grid(True, which='major', alpha=.18)
    legend = {'q1': 'Q1 array exact', 'q2': 'Q2 procedural exact', 'q3': 'Q3 sparse',
              'q4': 'Q4 sparse', 'q3-joint': 'Q3 joint', 'q4-joint': 'Q4 joint',
              'q3-512': 'Q3 sparse 512-step', 'q4-512': 'Q4 sparse 512-step'}
    fig.legend(handles.values(), [legend[k] for k in handles], loc='outside upper center',
               ncols=3, frameon=False, title='Neural seed 42 dashed, seed 0 solid')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    for horizontal in ('rounds', 'seconds'):
        plot(args.root, args.root / f'convergence-{horizontal}.png', horizontal)


if __name__ == '__main__':
    main()
