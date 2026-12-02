# SPDX-License-Identifier: BSL-1.0
"""Plot native average and current exploitability against history visits."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path, output):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    colors = {'cfr+': '#5e6572', 'dcfr+': '#94633b', 'pdcfr+': '#2166ac',
              'h-pdcfr+': '#b2182b', 'b-pdcfr+': '#419db7', 'bh-pdcfr+': '#ef694e'}
    fig, grid = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    floor = 1e-16
    for i, game in enumerate(('leduc', 'ld6')):
        for j, profile in enumerate(('average', 'current')):
            ax = grid[i, j]
            for mode, color in colors.items():
                points = [r for r in rows if r['game'] == game and r['schedule'] == mode and r['rounds']]
                ax.loglog([r['history_visits'] for r in points],
                          [max(floor, r[f'{profile}_exploit']) for r in points], label=mode,
                          color=color, linestyle='--' if mode.startswith(('b-', 'bh-')) else '-')
            ax.set_title(f'{game.upper()} · {profile} policy')
            ax.grid(True, alpha=.25)
            if not j:
                ax.set_ylabel('Exploitability (native units)')
            if i:
                ax.set_xlabel('Optimization history visits')
    grid[0, 0].legend(ncol=2, fontsize=8)
    fig.savefig(output, dpi=145)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.trace, args.output)
