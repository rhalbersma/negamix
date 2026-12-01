"""Archive measured depth-reference curves and matched-visit samples. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def effort(row):
    return row['search_visits']+row['setup_visits']


def read_case(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        path = row['blueprint']
        if path is not None:
            row['blueprint'] = Path(path).name
        if row.get('schema', 1) == 1:
            # Early traces had a root residual diagnostic that did not mask
            # unavailable actions. Keep it labeled and out of comparisons.
            row['legacy_unmasked_root_profile_residual'] = row.pop('root_profile_residual')
    return rows


def sampled(rows, coordinate, budget):
    latest = next((r for r in reversed(rows) if coordinate(r) <= budget), None)
    if latest is None:
        status = 'before_first_sample'
    elif coordinate(rows[-1]) < budget:
        status = 'right_censored'
    else:
        status = 'observed'
    return dict(status=status, last_observed=latest)


def summary(data):
    cases = {}
    for case, rows in data.items():
        first = rows[0]
        if np.any(np.diff([r['incumbent_loss'] for r in rows]) > 5e-9):
            raise ValueError(f'nonmonotone certified root for {case}')
        cases[case] = dict(start=first, last=rows[-1],
                           accepted=sum(r['accepted'] for r in rows),
                           samples_by_visits={b: sampled(rows, effort, b)
                                              for b in (1000, 10000, 50000, 100000, 250000)},
                           samples_by_seconds={b: sampled(rows, lambda r:r['elapsed_seconds'], b)
                                               for b in (1, 3, 5, 10, 30)})
    return cases


def panel(ax, data, cases, labels, xaxis, yaxis, ylabel, xlabel):
    for case, label in zip(cases, labels, strict=True):
        if case not in data:
            continue
        rows = data[case]
        x = [xaxis(r) for r in rows]
        y = [max(1e-11, 1000*r[yaxis]) for r in rows]
        ax.loglog(x, y, marker='o', ms=2.5, lw=1.2, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.22)
    ax.legend(frameon=False, fontsize=8)


def figures(data, mechanism, destination):
    fig, grid = plt.subplots(2, 2, figsize=(10.2, 7.5), layout='constrained')
    main = ('leduc-full', 'leduc-equilibrium-round', 'leduc-profile-round', 'leduc-caps-round')
    names = ('Full depth', 'Equilibrium LP', 'Fixed profile', 'Equilibrium LP with caps')
    panel(grid[0, 0], data, main, names, effort, 'exploitability',
          'Stitched exploitability (mBB/hand)', 'History visits incl. setup')
    panel(grid[0, 1], data, main, names, lambda r:r['elapsed_seconds'], 'pinned_loss',
          'Pinned-root security loss (mBB/hand)', 'Charged seconds')
    for ax, stage in zip(grid[1], ('older','later'), strict=True):
        cases = tuple(f'leduc-{stage}-{s}' for s in ('profile-full', 'equilibrium-round', 'profile-round'))
        labels = ('Full depth', 'Equilibrium LP', 'Fixed profile')
        cases += (f'leduc-neural-{stage}',)
        labels += ('Frozen NNUE value',)
        panel(ax, data, cases, labels, lambda r:r['elapsed_seconds'], 'incumbent_loss',
              'Accepted root loss (mBB/hand)', 'Charged seconds')
        ax.set_title(f'{stage.capitalize()} frozen policy')
    fig.savefig(destination / 'convergence.png', dpi=160)
    plt.close(fig)

    test = mechanism['minimal']
    fig, ax = plt.subplots(figsize=(6.3, 3.8), layout='constrained')
    for kind, label, color in [(1, 'Approach along type B', '#0968ac'), (2, 'Approach along type C', '#bb4c30')]:
        positive = [p for p in test['limits'] if p['type'] == kind and p['epsilon'] > 0]
        ax.semilogx([p['epsilon'] for p in positive], [p['conditional_values'][1] for p in positive],
                    '-o', ms=4, color=color, label=label)
    ax.axhline(0., c='0.45', ls=':', label='Two-cap choice at zero reach')
    ax.set(xlabel='Reach of the entering type', ylabel='Deviation value of type B', ylim=(-1.18, 1.18))
    ax.legend(frameon=False)
    fig.savefig(destination / 'zero-range-limits.png', dpi=160)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    raw = args.destination / 'raw'
    raw.mkdir(exist_ok=True)
    data = {}
    for path in sorted((args.source / 'runs').glob('*.jsonl')):
        rows = read_case(path)
        data[path.stem] = rows
        encoded = ''.join(json.dumps(row)+'\n' for row in rows).encode()
        (raw / (path.name+'.gz')).write_bytes(gzip.compress(encoded, mtime=0))
    eager = args.source / 'eager-neural'
    if eager.is_dir():
        destination = args.destination / 'eager-neural'
        destination.mkdir(exist_ok=True)
        for path in sorted(eager.glob('*.jsonl')):
            rows = read_case(path)
            encoded = ''.join(json.dumps(row)+'\n' for row in rows).encode()
            (destination / (path.name+'.gz')).write_bytes(gzip.compress(encoded, mtime=0))
    shutil.copyfile(args.source / 'mechanism.json', args.destination / 'mechanism.json')
    mechanism = json.loads((args.source / 'mechanism.json').read_text())
    (args.destination / 'summary.json').write_text(json.dumps(summary(data), indent=2)+'\n')
    figures(data, mechanism, args.destination)


if __name__ == '__main__':
    main()
