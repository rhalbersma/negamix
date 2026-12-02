"""Combine the final screen and earlier belief grid. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from evaluate_sog_belief import BUDGETS, CONTEXTS, RESOLVERS
from sog_belief_replay import SEEDS, STAGES


def report(root):
    by_key = {}
    for folder in ('screen', 'grid'):
        for c in CONTEXTS:
            file = root/folder/f'{c}.jsonl'
            for line in file.read_text().splitlines():
                row = json.loads(line)
                key = c, row['training_seed'], row['stage'], row['simulations']
                if key in by_key or tuple(r['seed'] for r in row['runs']) != RESOLVERS:
                    raise ValueError(f'invalid grid row {key}')
                by_key[key] = row
    with (root/'grid.csv').open('w', newline='') as csv_file:
        writer = csv.writer(csv_file, lineterminator='\n')
        writer.writerow(['context', 'train_seed', 'episodes', 'simulations', 'mixture_mbb', 'mean_mbb',
                         'resolver_0_mbb', 'resolver_42_mbb', 'median_seconds', 'peak_rss_bytes',
                         'history_visits_0', 'history_visits_42', 'extra_belief_bytes'])
        for c in CONTEXTS:
            for seed in SEEDS:
                for stage in STAGES:
                    for budget in BUDGETS:
                        key = c, seed, stage, budget
                        row = by_key[key]
                        runs = row['runs']
                        work = [r['work'] for r in runs]
                        writer.writerow([*key, row['exact_mixture_mbb'], row['mean_mbb'],
                                         *(r['exact_mbb'] for r in runs), row['median_seconds'],
                                         max(r['peak_rss_bytes'] for r in runs),
                                         *(x.get('history_visits', x.get('visits')) for x in work),
                                         max(x.get('extra_belief_bytes', 0) for x in work)])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    opt = parser.parse_args()
    report(opt.directory)
