"""Plot LD6 Q1 exploitability against rounds for PDCFR+ and CFR+. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='results/ld6-four-quadrant')
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for method, color in (('pdcfr+', '#1f5fa8'), ('cfr+', '#c2611f')):
        directory = args.root / f'q1-{method}'
        run = json.loads((directory / 'run.json').read_text())
        with np.load(directory / 'curve.npz') as data:
            curve = data['average']
        rounds = np.arange(1, len(curve))
        ax.loglog(rounds, curve[1:], color=color, lw=1.2, label=f'{method.upper()} (Q1)')
        for m in run['milestones']:
            ax.plot(m['iteration'], m['average'], 'o', color=color, ms=3)
        if run['unreached']:
            ax.annotate(f"censored at {run['final_iteration']:,}\n{run['final_average']:.2e}",
                        (run['final_iteration'], run['final_average']), xytext=(-110, 18),
                        textcoords='offset points', fontsize=8, color=color,
                        arrowprops=dict(arrowstyle='-', color=color, lw=.6))
    for level in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        ax.axhline(level, color='#999999', lw=.5, ls=':')
    ax.set_xlabel('round')
    ax.set_ylabel('half-NashConv of realization average (native units)')
    ax.set_title('LD6, exact materialized tabular (Q1)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.root / 'q1-convergence.png')


if __name__ == '__main__':
    main()
