"""Produce compact raw archives and plotted comparisons. SPDX-License-Identifier: BSL-1.0."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def figure(root, output):
    fig, grid = plt.subplots(2, 2, figsize=(11, 7.3), sharey=True, layout='constrained')
    axes = list(grid.flat)
    channels = ['iteration', 'traversals', 'optimizer_steps', 'elapsed']
    labels = ['Strategic iterations', 'Training tree passes', 'Gradient steps', 'Training wall-clock time (s)']
    for case, color, label in [
        ('A', '#313b72', 'Tabular CFR+'),
        ('B', '#9467bd', 'Policy only'),
        ('C', '#c45d04', 'Regret only'),
        ('D', '#2a9d8f', 'Average memory only'),
        ('E', '#818181', 'CFVs only'),
        ('F', '#8c564b', 'Beliefs only'),
        ('G', '#e7a25b', 'Regret + average memory'),
        ('H', '#ba2536', 'Complete gradient NNUE'),
    ]:
        paths = sorted((root / 'hybrids').glob(f'hybrid-leduc-*-{case}-cfr+-normalized-6-D.jsonl'))
        for index, file in enumerate(paths):
            data = records(file)[1:]
            for ax, channel in zip(axes, channels):
                y = 'neural_average' if case in 'DGH' else 'average'
                if channel == 'optimizer_steps' and case == 'A':
                    continue
                ax.plot([row[channel] for row in data], [max(1e-13, row[y]) * 1000 for row in data],
                        color=color, alpha=1 if index == 0 else .40,
                        label=label if index == 0 else None)
                if case == 'H':
                    ax.plot([row[channel] for row in data], [row['average'] * 1000 for row in data],
                            color=color, alpha=.7, linestyle=':',
                            label='Exact average of neural play' if index == 0 else None)
    for ax, label in zip(axes, labels):
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.set_xlabel(label)
        ax.axhline(1., color='black', linewidth=.7, linestyle='--')
        ax.grid(alpha=.22, which='both')
    for ax in grid[:, 0]:
        ax.set_ylabel('Exact exploitability (mBB/hand)')
    fig.suptitle('Standard Leduc · realization-average policy · two matched seeds')
    axes[0].legend(ncol=2, fontsize=8)
    fig.savefig(output / 'leduc-hybrids.png', dpi=150)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, layout='constrained')
    for panel, channel in zip(panels, ('iteration', 'elapsed')):
        for index, file in enumerate(sorted((root / 'reference').glob('reference-leduc-*.jsonl'))):
            data = records(file)[1:]
            for key, desc, color, timing in [
                ('exact_average', 'Tabular CFR+', '#313b72', 'elapsed'),
                ('full_rank_average', 'Archived full rank', '#2a9d8f', 'full_rank_elapsed'),
            ]:
                panel.plot([r[timing if channel == 'elapsed' else channel] for r in data],
                           [1000 * r[key] for r in data], '.-', color=color,
                           alpha=1 if index == 0 else .42, label=desc if index == 0 else None)
        for index, file in enumerate(sorted((root / 'factor').glob('factor-leduc-cfr+-?.jsonl'))):
            data = records(file)
            panel.plot([r[channel] for r in data], [r['average'] * 1000 for r in data],
                       color='#c45d04', alpha=1 if index == 0 else .42,
                       label='Width-64 analytic projection' if index == 0 else None)
        panel.axhline(1., color='gray', linestyle='--', linewidth=.7)
        panel.axhline(.001, color='gray', linestyle=':', linewidth=.7)
        panel.set(xscale='log', yscale='log',
                  xlabel='Strategic iterations' if channel == 'iteration' else 'Training wall-clock time (s)')
        panel.grid(alpha=.22, which='both')
    panels[0].set_ylabel('Exact exploitability (mBB/hand)')
    panels[0].legend(fontsize=8)
    fig.suptitle('Standard Leduc · reference and accurate neural projection')
    fig.savefig(output / 'leduc-reference.png', dpi=150)
    plt.close(fig)


def summary(root, output):
    rows = []
    for path in sorted((root / 'hybrids').glob('*.jsonl')):
        seq = records(path)[1:]
        if not seq:
            continue
        last = seq[-1]
        rows.append(dict(run=path.stem, iteration=last['iteration'],
                         elapsed=last['elapsed'], current=last['current'],
                         exact_average=last['average'], neural_average=last['neural_average'],
                         best_current=min(r['current'] for r in seq),
                         best_exact_average=min(r['average'] for r in seq),
                         best_neural_average=min(r['neural_average'] for r in seq),
                         optimizer_steps=last['optimizer_steps'], traversals=last['traversals']))
    with (output / 'hybrid-summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bootstrap', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    figure(args.runs, args.output)
    summary(args.runs, args.output)
    for folder in sorted(x for x in args.runs.iterdir() if x.is_dir()):
        raw = [path for path in sorted(folder.rglob('*'))
               if path.suffix in ('.json', '.jsonl', '.npz') and path.stat().st_size]
        if folder.name == 'hybrids':
            for key, group in (
                ('leduc-0', [p for p in raw if p.name.startswith('hybrid-leduc-0-')]),
                ('leduc-42', [p for p in raw if p.name.startswith('hybrid-leduc-42-')]),
                ('small', [p for p in raw if not p.name.startswith('hybrid-leduc-')]),
            ):
                package(args.output / f'hybrids-{key}-raw.tar.gz',
                        ((path, str(path.relative_to(args.runs))) for path in group))
        else:
            package(args.output / f'{folder.name}-raw.tar.gz',
                    ((path, str(path.relative_to(args.runs))) for path in raw))
    package(output=args.output / 'bootstrap-raw.tar.gz',
            items=((path, f'bootstrap-{index}/{path.name}') for index, folder in enumerate(args.bootstrap)
                   for path in sorted(folder.glob('*.json*')) if path.stat().st_size))


def package(output, items):
    with gzip.GzipFile(output, 'wb', mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode='w') as archive:
            for path, name in items:
                with path.open('rb') as stream:
                    info = tarfile.TarInfo(name)
                    info.size = path.stat().st_size
                    archive.addfile(info, stream)


if __name__ == '__main__':
    main()
