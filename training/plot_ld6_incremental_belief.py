"""Plot the frozen LD6 search grid. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    seeds = sorted({r['seed'] for r in rows})
    depths = sorted({r['horizon'] for r in rows})
    styles = {'gathered': ('Gathered FP64', '#202936', 'o'),
              'exact': ('Incremental FP64', '#197bb8', 's'),
              'clipped': ('Clipped uint8', '#b13b32', 'x'),
              'adaptive': ('Extended-range coarse', '#b67819', '^'),
              'fine': ('Fine uint16', '#20805b', 'D')}
    fig, grid = plt.subplots(len(seeds), len(depths), figsize=(11, 6), squeeze=False,
                             sharey=True, layout='constrained')
    for (i, seed) in enumerate(seeds):
        for (j, depth) in enumerate(depths):
            ax = grid[i, j]
            for mode, (label, color, marker) in styles.items():
                points = sorted((r for r in rows if (r['seed'], r['horizon'], r['mode'])
                                 == (seed, depth, mode)), key=lambda r: r['iterations'])
                ax.loglog([r['setup_seconds'] + r['seconds'] for r in points],
                          [r['exploitability'] for r in points], label=label,
                          color=color, marker=marker, markersize=4, linewidth=1.3)
            ax.set_title(f'Seed {seed} · depth {depth[1:]}')
            ax.grid(True, which='major', alpha=.28)
            if j == 0:
                ax.set_ylabel('Exact exploitability (LD6 units)')
            if i == len(seeds) - 1:
                ax.set_xlabel('Single-core search time (s)')
    grid[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path.with_name('search-time.png'), dpi=150)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    plot(parser.parse_args().trace)
