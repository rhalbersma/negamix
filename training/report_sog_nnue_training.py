"""Render the SoG learning × search grid from exact deployment traces. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    opt = parser.parse_args()
    traces = {}
    for path in sorted(opt.directory.glob('grid-*.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row['training_seed'], row['checkpoint'], row['simulations']
            if key in traces:
                raise ValueError(f'duplicate grid entry {key}')
            traces[key] = row
    if not traces:
        raise ValueError('no deployment traces')
    stages, budgets = (0, 128, 512), (0, 33, 100, 300, 1000)
    seeds = sorted({key[0] for key in traces})
    with (opt.directory/'grid.csv').open('w', newline='') as destination:
        writer = csv.writer(destination, lineterminator='\n')
        writer.writerow(['train_seed', 'episodes', 'simulations', 'resolve_seeds', 'exact_mixture_mbb',
                         'mean_seed_mbb', 'min_seed_mbb', 'max_seed_mbb', 'train_seconds', 'deploy_median_seconds'])
        for seed in seeds:
            for stage in stages:
                for budget in budgets:
                    row = traces.get((seed, stage, budget))
                    if row is None:
                        writer.writerow([seed, stage, budget]+['']*7)
                        continue
                    individual = [x['exploit_mbb'] for x in row['seeds']]
                    writer.writerow([seed, stage, budget, len(individual), row['exact_seed_mixture_mbb'],
                                     row['mean_seed_mbb'], min(individual), max(individual),
                                     row['training_seconds'], row['seconds']])
    fig, panels = plt.subplots(len(seeds), 2, squeeze=False, figsize=(10, 4*len(seeds)), layout='constrained')
    for index, seed in enumerate(seeds):
        for axis, keys, choices, first, title in (
            (panels[index, 0], stages, budgets, True, 'Self-play episodes'),
            (panels[index, 1], budgets, stages, False, 'Search simulations'),
        ):
            for choice in choices:
                x, y = [], []
                for key in keys:
                    pair = (key, choice) if first else (choice, key)
                    row = traces.get((seed, *pair))
                    if row is not None:
                        x.append(key)
                        y.append(row)
                if x:
                    color = axis.plot(x, [r['exact_seed_mixture_mbb'] for r in y], marker='o',
                                      label=f'{choice} '+('sims' if first else 'episodes'))[0].get_color()
                    axis.plot(x, [r['mean_seed_mbb'] for r in y], linestyle=':', color=color)
                    individuals = [[x['exploit_mbb'] for x in r['seeds']] for r in y]
                    axis.fill_between(x, [min(xs) for xs in individuals], [max(xs) for xs in individuals],
                                      color=color, alpha=.12)
            axis.set(xlabel=title, ylabel='Exploitability (mBB/hand)', title=f'Training seed {seed}',
                     yscale='log')
            axis.set_xscale('symlog', linthresh=33)
            axis.set_xticks(keys, labels=[str(k) for k in keys])
            axis.grid(alpha=.22, which='both')
            axis.legend(fontsize=8, title='Solid: exact mixture\nDotted: individual mean', title_fontsize=7)
    fig.savefig(opt.directory/'learning-search.png', dpi=180)


if __name__ == '__main__':
    main()
