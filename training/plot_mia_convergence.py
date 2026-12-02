# SPDX-License-Identifier: BSL-1.0
"""Plot current and realization-average Mia exploitability."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from mia_units import MBB_PER_CASH_UNIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    schedules = list(dict.fromkeys(r['schedule'] for r in rows))
    fig, grid = plt.subplots(1, 2, figsize=(9.5, 3.8), layout='constrained')
    for ax, name in zip(grid, ('average', 'current'), strict=True):
        for schedule in schedules:
            points = [r for r in rows if r['rounds'] > 0 and r['schedule'] == schedule]
            ax.loglog([r['rounds'] for r in points], [MBB_PER_CASH_UNIT*r[name+'_exploit'] for r in points],
                      linestyle='--' if schedule in ('b', 'bh') else '-', label=schedule, marker='.')
        ax.set_title(f'{name.title()} policy')
        ax.set_xlabel('Rounds per local game')
        ax.grid(True, alpha=.25)
    grid[0].set_ylabel('Exploitability (mBB/hand)')
    grid[0].legend(ncol=2, fontsize=8)
    fig.savefig(args.output, dpi=145)


if __name__ == '__main__':
    main()
