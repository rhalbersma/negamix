# SPDX-License-Identifier: BSL-1.0
"""Tables and log-log plots for docs/kp3-first-principles.md from the stage archives (gzip JSON)."""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results/calibration/kp3-first-principles'
TH = ('0.1', '0.01', '0.001', '0.0002473')


def load(rel):
    return json.load(gzip.open(ROOT / rel, 'rt'))


def fmt(x):
    if x is None:
        return '—'
    return f'{x:.3g}' if isinstance(x, float) else (f'{x / 1e6:.2f}M' if x >= 1e6 else f'{x / 1e3:.1f}k' if x >= 1e4 else str(x))


def worst(vals):
    """Across seeds: None if any seed did not reach, else the max (conservative)."""
    return None if any(v is None for v in vals) else max(vals)


def table(rel, unit='games', which=('current', 'average'), kind='sustained'):
    rows = load(rel)
    groups = defaultdict(list)
    for r in rows:
        groups[r['summary']['label']].append(r['summary'])
    out = [f'| run | seeds | ' + ' | '.join(f'{w[:3]} {t}' for w in which for t in TH) + ' | final cur | final avg |',
           '|---|---|' + '---|' * (len(which) * len(TH) + 2)]
    for lab, ss in groups.items():
        cells = [fmt(worst([s[w][unit][t][kind] for s in ss])) for w in which for t in TH]
        out.append(f'| {lab} | {len(ss)} | ' + ' | '.join(cells) +
                   f" | {max(s['final']['current'] for s in ss):.2e} | {max(s['final']['average'] for s in ss):.2e} |")
    return '\n'.join(out)


def plot(rels, png, unit='games', which='average', include=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for rel in rels:
        for r in load(rel):
            lab = r['summary']['label']
            if include and not any(k in lab for k in include) or r['summary']['seed'] != 0:
                continue
            x = np.array(r['trace'][unit], float)
            ax.loglog(np.maximum(x, 1), r['trace'][which], lw=1, label=lab)
    for t in TH:
        ax.axhline(float(t), color='gray', ls=':', lw=.7)
    ax.set_xlabel(unit); ax.set_ylabel(f'half-NashConv ({which})'); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(ROOT / png, dpi=110)


if __name__ == '__main__':
    print(table(sys.argv[1], *(sys.argv[2:3] or ['games'])))
